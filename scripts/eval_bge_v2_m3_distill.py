#!/usr/bin/env python
"""P6-2 Step 2: Evaluate Same-Model Reversal of `BAAI/bge-reranker-v2-m3`
(Zero-Shot vs Zero-Gold Distilled) on Unseen-4,277 & Holdout-600, directly
comparing with `bge-reranker-base` (278M) and `func_v3`.
"""
from __future__ import annotations

import gzip
import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from rerank import load_corpus, load_instances, minmax_per_row
from val_query_profile_o1 import AUD, LBL, SR, paired_bootstrap_p, per_query_metrics


def main() -> None:
    pkg_path = AUD / "ce_distill_pkg" / "ce_distill_data.json.gz"
    npz_path = AUD / "ce_distill_pkg" / "ce_bge_v2_m3_unseen4200_scores.npz"

    with gzip.open(pkg_path, "rt", encoding="utf-8") as fh:
        pkg = json.load(fh)
    h600_set = set(pkg["h600_qids"])
    unseen_set = set(pkg["eval_unseen_qids"])

    sc = np.load(npz_path, allow_pickle=True)
    zs_map: Dict[Tuple[str, int], float] = {
        (str(q), int(si)): float(z) for q, si, z in zip(sc["qids"], sc["sis"], sc["zs_scores"])
    }
    dist_map: Dict[Tuple[str, int], float] = {
        (str(q), int(si)): float(d) for q, si, d in zip(sc["qids"], sc["sis"], sc["dist_scores"])
    }
    zs_ms = float(sc["zs_ms_per_q"][0])
    dist_ms = float(sc["dist_ms_per_q"][0])
    train_sec = float(sc["train_sec"][0])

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

        for split_name, qset in [("Unseen_4277", unseen_set), ("Holdout_600", h600_set)]:
            sel = np.array([i for i, q in enumerate(qids) if q in qset], dtype=np.int32)
            sqids = [qids[i] for i in sel]
            sidx = idx[sel]
            sfam = s_fam[sel]
            ord_f = np.argsort(-sfam, axis=1)

            top20 = np.zeros_like(sfam, dtype=bool)
            zs_m = np.full_like(sfam, -1e9, dtype=np.float32)
            dist_m = np.full_like(sfam, -1e9, dtype=np.float32)
            for r, qid in enumerate(sqids):
                for pos in range(20):
                    c = int(ord_f[r, pos])
                    top20[r, c] = True
                    si = int(sidx[r, c])
                    zs_m[r, c] = zs_map.get((qid, si), 0.0)
                    dist_m[r, c] = dist_map.get((qid, si), 0.0)

            def norm20(mat):
                out = np.zeros_like(mat, dtype=np.float32)
                for r in range(mat.shape[0]):
                    mk = top20[r]
                    v = mat[r, mk]
                    lo, hi = float(v.min()), float(v.max())
                    out[r, mk] = (v - lo) / (hi - lo) if hi - lo > 1e-8 else 0.5
                return out

            zs_n = norm20(zs_m)
            dist_n = norm20(dist_m)
            t20_b = np.where(top20, 5.0, 0.0).astype(np.float32)
            m_fam = per_query_metrics(sfam, sidx, skill_ids, sqids, gold)

            for cname, smat in [
                ("1_family_oof", sfam),
                ("2_v2m3_zeroshot_only", t20_b + zs_n),
                ("3_fam+v2m3_zeroshot(w=0.5)", sfam + t20_b + 0.5 * zs_n),
                ("4_v2m3_distilled_only", t20_b + dist_n),
                ("5_fam+v2m3_distilled(w=0.5)", sfam + t20_b + 0.5 * dist_n),
                ("6_fam+v2m3_distilled(w=0.8)", sfam + t20_b + 0.8 * dist_n),
            ]:
                m = per_query_metrics(smat, sidx, skill_ids, sqids, gold)
                row = {
                    "retriever": ret_name, "split": split_name, "n": len(sqids), "config": cname,
                    "R@1": float(m["R@1"].mean()), "R@5": float(m["R@5"].mean()),
                    "R@10": float(m["R@10"].mean()), "MRR@10": float(m["MRR@10"].mean()),
                    "fail@10": float(m["fail@10"].mean()),
                }
                if not cname.startswith("1_"):
                    _, sg1 = paired_bootstrap_p(m["R@1"], m_fam["R@1"])
                    _, sg5 = paired_bootstrap_p(m["R@5"], m_fam["R@5"])
                    _, sg10 = paired_bootstrap_p(m["R@10"], m_fam["R@10"])
                    _, sgm = paired_bootstrap_p(m["MRR@10"], m_fam["MRR@10"])
                    row.update({
                        "dR1": float((m["R@1"] - m_fam["R@1"]).mean()), "sig1": sg1,
                        "dR5": float((m["R@5"] - m_fam["R@5"]).mean()), "sig5": sg5,
                        "dR10": float((m["R@10"] - m_fam["R@10"]).mean()), "sig10": sg10,
                        "dMRR": float((m["MRR@10"] - m_fam["MRR@10"]).mean()), "sigM": sgm,
                    })
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(AUD / "ce_bge_v2_m3_eval_summary.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P6-2：同名逆转蒸馏 `BAAI/bge-reranker-v2-m3`（568M 长上下文 · 零 Gold 泄漏 · 零 LLM 推理）",
        "",
        f"- **直接呼应第 2 章反派基线**：同一模型 `BAAI/bge-reranker-v2-m3`（max_len=768，Head+Tail 截断），V100 GPU 1 零 Gold 蒸馏 2 轮耗时 `{train_sec:.1f}s`，推理延迟 `{dist_ms:.2f} ms/query`（vs Zero-Shot `{zs_ms:.2f} ms/query`）。",
        "",
    ]
    for sp in ("Unseen_4277", "Holdout_600"):
        md += [
            f"## {sp}",
            "",
            "| 底座 | 配置 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs fam) | MRR@10 (Δ vs fam) | fail@10 |",
            "|---|---|---|---|---|---|---:|",
        ]
        for _, r in df[df["split"] == sp].iterrows():
            if r["config"].startswith("1_"):
                md.append(f"| `{r['retriever']}` | `{r['config']}` | {r['R@1']:.4f} | {r['R@5']:.4f} | {r['R@10']:.4f} | {r['MRR@10']:.4f} | {r['fail@10']:.1%} |")
            else:
                md.append(
                    f"| `{r['retriever']}` | **`{r['config']}`** | "
                    f"**{r['R@1']:.4f}** ({r['dR1']:+.4f} {r['sig1']}) | "
                    f"**{r['R@5']:.4f}** ({r['dR5']:+.4f} {r['sig5']}) | "
                    f"**{r['R@10']:.4f}** ({r['dR10']:+.4f} {r['sig10']}) | "
                    f"**{r['MRR@10']:.4f}** ({r['dMRR']:+.4f} {r['sigM']}) | {r['fail@10']:.1%} |"
                )
        md.append("")

    out_md = AUD / "ce_bge_v2_m3_eval_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
