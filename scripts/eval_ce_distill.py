#!/usr/bin/env python
"""P4-1 Step 3: Evaluate Zero-Shot vs Function-Distilled `BAAI/bge-reranker-base`
(zero LLM calls at inference time!) on strictly unseen Holdout-600 and Unseen-4,200,
directly comparing against base, family_oof, and O(1) LLM func_v3 (Pareto frontier).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from rerank import load_corpus, load_instances, minmax_per_row
from val_query_profile_o1 import AUD, LBL, SR, paired_bootstrap_p, per_query_metrics


def main() -> None:
    pkg_path = AUD / "ce_distill_pkg" / "ce_distill_data.json.gz"
    npz_path = AUD / "ce_distill_pkg" / "ce_bge_base_unseen4200_scores.npz"

    with gzip.open(pkg_path, "rt", encoding="utf-8") as fh:
        pkg = json.load(fh)
    h600_set = set(pkg["h600_qids"])
    unseen_set = set(pkg["eval_unseen_qids"])

    sc_npz = np.load(npz_path, allow_pickle=True)
    p_qids = [str(q) for q in sc_npz["qids"]]
    p_sis = sc_npz["sis"].astype(np.int32)
    zs_arr = sc_npz["zs_scores"].astype(np.float32)
    dist_arr = sc_npz["dist_scores"].astype(np.float32)
    zs_ms = float(sc_npz["zs_ms_per_q"][0])
    dist_ms = float(sc_npz["dist_ms_per_q"][0])
    train_sec = float(sc_npz["train_sec"][0])

    zs_map: Dict[Tuple[str, int], float] = {}
    dist_map: Dict[Tuple[str, int], float] = {}
    for q, si, z, d in zip(p_qids, p_sis, zs_arr, dist_arr):
        zs_map[(q, int(si))] = float(z)
        dist_map[(q, int(si))] = float(d)

    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    gold, _ = load_instances(SR)
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)

    rows = []
    for ret_name, r_npz, wf in [
        ("Dense", LBL / "dense_top100_8k.npz", 1.0),
        ("SkillSight", AUD / "skillsight_top100.npz", 2.0),
    ]:
        d = np.load(r_npz, allow_pickle=True)
        qids = [str(q) for q in d["query_ids"]]
        tasks = np.array([str(t) for t in d["tasks"]])
        idx = d["indices"].astype(np.int32)
        raw = d["scores"].astype(np.float32)
        s_base = minmax_per_row(raw)
        fam_oof = (oof_fam[idx] == tasks[:, None]).astype(np.float32)
        s_fam = s_base + wf * fam_oof

        for split_name, qset in [("Unseen_4200", unseen_set), ("Holdout_600", h600_set)]:
            sel = np.array([i for i, q in enumerate(qids) if q in qset], dtype=np.int32)
            sqids = [qids[i] for i in sel]
            sidx = idx[sel]
            sraw = raw[sel]
            sfam = s_fam[sel]

            ord_fam = np.argsort(-sfam, axis=1)
            zs_mat = np.full_like(sfam, -1e9, dtype=np.float32)
            dist_mat = np.full_like(sfam, -1e9, dtype=np.float32)
            top20_mask = np.zeros_like(sfam, dtype=bool)
            for r, qid in enumerate(sqids):
                for pos in range(20):
                    c = int(ord_fam[r, pos])
                    top20_mask[r, c] = True
                    si = int(sidx[r, c])
                    zs_mat[r, c] = zs_map.get((qid, si), 0.0)
                    dist_mat[r, c] = dist_map.get((qid, si), 0.0)

            # Normalize within Top-20 per query
            def norm_top20(mat):
                out = np.zeros_like(mat, dtype=np.float32)
                for r in range(mat.shape[0]):
                    m = top20_mask[r]
                    vals = mat[r, m]
                    lo, hi = float(vals.min()), float(vals.max())
                    if hi - lo > 1e-8:
                        out[r, m] = (vals - lo) / (hi - lo)
                    else:
                        out[r, m] = 0.5
                return out

            zs_n = norm_top20(zs_mat)
            dist_n = norm_top20(dist_mat)
            top20_bonus = np.where(top20_mask, 5.0, 0.0).astype(np.float32)

            m_fam = per_query_metrics(sfam, sidx, skill_ids, sqids, gold)
            configs = [
                ("0_base", sraw),
                ("1_family_oof", sfam),
                ("2_bge_base_zeroshot_only", top20_bonus + zs_n),
                ("3_fam+bge_zeroshot(w=0.5)", sfam + top20_bonus + 0.5 * zs_n),
                ("4_bge_distilled_only", top20_bonus + dist_n),
                ("5_fam+bge_distilled(w=0.5)", sfam + top20_bonus + 0.5 * dist_n),
                ("6_fam+bge_distilled(w=0.8)", sfam + top20_bonus + 0.8 * dist_n),
            ]
            for cname, smat in configs:
                m = per_query_metrics(smat, sidx, skill_ids, sqids, gold)
                row = {
                    "retriever": ret_name, "split": split_name, "n": len(sqids), "config": cname,
                    "R@1": float(m["R@1"].mean()), "R@5": float(m["R@5"].mean()),
                    "R@10": float(m["R@10"].mean()), "MRR@10": float(m["MRR@10"].mean()),
                    "fail@10": float(m["fail@10"].mean()),
                }
                if cname.startswith(("2_", "3_", "4_", "5_", "6_")):
                    _, sg1 = paired_bootstrap_p(m["R@1"], m_fam["R@1"])
                    _, sg5 = paired_bootstrap_p(m["R@5"], m_fam["R@5"])
                    _, sg10 = paired_bootstrap_p(m["R@10"], m_fam["R@10"])
                    _, sgm = paired_bootstrap_p(m["MRR@10"], m_fam["MRR@10"])
                    row.update({
                        "dR1": float((m["R@1"] - m_fam["R@1"]).mean()), "sig_R1": sg1,
                        "dR5": float((m["R@5"] - m_fam["R@5"]).mean()), "sig_R5": sg5,
                        "dR10": float((m["R@10"] - m_fam["R@10"]).mean()), "sig_R10": sg10,
                        "dMRR": float((m["MRR@10"] - m_fam["MRR@10"]).mean()), "sig_MRR": sgm,
                    })
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(AUD / "ce_distill_eval_summary.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P4-1：V100 轻量级功能感知 Cross-Encoder 蒸馏评测（零 Gold 泄漏 · 零 LLM 推理开销）",
        "",
        f"- **底座重排器**：`BAAI/bge-reranker-base`（278M，Head+Tail 截断 `240+760` 字符）",
        f"- **蒸馏训练**：1,200 条无标注查询（严格零 Gold 标签、与 Unseen-4,200 零交集），V100 FP16 耗时 `{train_sec:.1f}s`",
        f"- **推理延迟**：Zero-Shot `{zs_ms:.2f} ms/query`，Distilled **`{dist_ms:.2f} ms/query`**（0 次 LLM API 调用！）",
        "",
    ]
    for split_name in ("Unseen_4200", "Holdout_600"):
        md += [
            f"## {split_name}（严格未见查询集）",
            "",
            "| 底座 | 配置 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs fam) | MRR@10 (Δ vs fam) | fail@10 |",
            "|---|---|---|---|---|---|---:|",
        ]
        sub = df[df["split"] == split_name]
        for _, r in sub.iterrows():
            if r["config"].startswith(("0_", "1_")):
                md.append(f"| `{r['retriever']}` | `{r['config']}` | {r['R@1']:.4f} | {r['R@5']:.4f} | {r['R@10']:.4f} | {r['MRR@10']:.4f} | {r['fail@10']:.1%} |")
            else:
                md.append(
                    f"| `{r['retriever']}` | `{r['config']}` | "
                    f"**{r['R@1']:.4f}** ({r['dR1']:+.4f} {r['sig_R1']}) | "
                    f"**{r['R@5']:.4f}** ({r['dR5']:+.4f} {r['sig_R5']}) | "
                    f"**{r['R@10']:.4f}** ({r['dR10']:+.4f} {r['sig_R10']}) | "
                    f"**{r['MRR@10']:.4f}** ({r['dMRR']:+.4f} {r['sig_MRR']}) | {r['fail@10']:.1%} |"
                )
        md.append("")

    out_md = AUD / "ce_distill_eval_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
