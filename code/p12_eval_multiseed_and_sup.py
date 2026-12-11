#!/usr/bin/env python
"""P1-2 Evaluation: Multi-Seed Robustness (3 seeds: 42, 100, 2026 -> mean ± std)
and Gold-Supervised Upper Bound Comparison on Strict Unseen-4,277 (using
100% metadata-free `fam_pred_soft`).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL = BASE / "标注"
SR = Path(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight"
    r"\复现实验\SkillSight复现\third_party\SR-Agents-main"
)
sys.path.insert(0, str(AUD))

from rerank import load_corpus, load_instances, minmax_per_row
from val_query_profile_o1 import paired_bootstrap_p, per_query_metrics


def load_score_map(npz_path: Path) -> Dict[Tuple[str, int], float]:
    d = np.load(npz_path, allow_pickle=True)
    return {(str(q), int(si)): float(sc) for q, si, sc in zip(d["qids"], d["sis"], d["dist_scores"])}


def main() -> None:
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    gold, _ = load_instances(SR)

    oof_sfam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    oof_q_probs = np.load(AUD / "_oof_pred_query_probs_5fold.npy")
    q_classes = np.load(AUD / "_oof_pred_query_classes.npy", allow_pickle=True).astype(str).tolist()
    sfam_to_6 = {c: i for i, c in enumerate(q_classes)}
    oof_s6 = np.array([sfam_to_6.get(f, -1) for f in oof_sfam], dtype=np.int32)

    with gzip.open(AUD / "ce_distill_pkg" / "ce_distill_data.json.gz", "rt", encoding="utf-8") as fh:
        unseen_set = set(json.load(fh)["eval_unseen_qids"])

    pkg_dir = AUD / "ce_distill_pkg"
    run_maps = {
        "seed42": load_score_map(pkg_dir / "ce_bge_base_unseen4200_scores.npz"),
        "seed100": load_score_map(pkg_dir / "ce_bge_base_seed100_scores.npz"),
        "seed2026": load_score_map(pkg_dir / "ce_bge_base_seed2026_scores.npz"),
        "gold_supervised": load_score_map(pkg_dir / "ce_bge_base_goldsup_scores.npz"),
    }

    rows = []
    summary_rows = []
    for ret_name, r_npz, wf in [
        ("Dense", LBL / "dense_top100_8k.npz", 1.0),
        ("SkillSight", AUD / "skillsight_top100.npz", 2.0),
    ]:
        d = np.load(r_npz, allow_pickle=True)
        qids_all = [str(q) for q in d["query_ids"]]
        idx_all = d["indices"].astype(np.int32)
        raw_all = d["scores"].astype(np.float32)

        sel = np.array([i for i, q in enumerate(qids_all) if q in unseen_set], dtype=np.int32)
        sqids = [qids_all[i] for i in sel]
        sidx = idx_all[sel]
        sbase = minmax_per_row(raw_all[sel])

        cand_s6 = oof_s6[sidx]
        sfam_soft = np.zeros_like(sbase, dtype=np.float32)
        vm = cand_s6 >= 0
        rids = np.broadcast_to(sel[:, None], sidx.shape)
        sfam_soft[vm] = oof_q_probs[rids[vm], cand_s6[vm]]
        s_fam = sbase + wf * sfam_soft
        ord_f = np.argsort(-s_fam, axis=1)

        m_fam = per_query_metrics(s_fam, sidx, skill_ids, sqids, gold)

        def eval_ce(cmap):
            dn = np.zeros_like(s_fam, dtype=np.float32)
            t20 = np.zeros_like(s_fam, dtype=bool)
            for r, qid in enumerate(sqids):
                vals, cols = [], []
                for pos in range(20):
                    c = int(ord_f[r, pos])
                    t20[r, c] = True
                    cols.append(c)
                    vals.append(cmap.get((qid, int(sidx[r, c])), 0.0))
                arr = np.array(vals, dtype=np.float32)
                lo, hi = float(arr.min()), float(arr.max())
                normed = (arr - lo) / (hi - lo) if hi - lo > 1e-8 else np.full_like(arr, 0.5)
                for c, v in zip(cols, normed):
                    dn[r, c] = v
            smat = s_fam + np.where(t20, 5.0, 0.0).astype(np.float32) + 0.5 * dn
            return per_query_metrics(smat, sidx, skill_ids, sqids, gold)

        seed_metrics = {}
        for tag, cmap in run_maps.items():
            m = eval_ce(cmap)
            seed_metrics[tag] = m
            _, s1 = paired_bootstrap_p(m["R@1"], m_fam["R@1"])
            _, s10 = paired_bootstrap_p(m["R@10"], m_fam["R@10"])
            rows.append({
                "retriever": ret_name, "run": tag,
                "R@1": float(m["R@1"].mean()), "dR1_fam": float((m["R@1"] - m_fam["R@1"]).mean()), "sig1": s1,
                "R@5": float(m["R@5"].mean()), "dR5_fam": float((m["R@5"] - m_fam["R@5"]).mean()),
                "R@10": float(m["R@10"].mean()), "dR10_fam": float((m["R@10"] - m_fam["R@10"]).mean()), "sig10": s10,
                "MRR@10": float(m["MRR@10"].mean()), "fail@10": float(m["fail@10"].mean()),
            })

        # Compute 3-seed mean ± std and zero-gold recovery vs supervised upper bound
        r1s = [float(seed_metrics[s]["R@1"].mean()) for s in ("seed42", "seed100", "seed2026")]
        r5s = [float(seed_metrics[s]["R@5"].mean()) for s in ("seed42", "seed100", "seed2026")]
        r10s = [float(seed_metrics[s]["R@10"].mean()) for s in ("seed42", "seed100", "seed2026")]
        mrrs = [float(seed_metrics[s]["MRR@10"].mean()) for s in ("seed42", "seed100", "seed2026")]

        sup_r1 = float(seed_metrics["gold_supervised"]["R@1"].mean())
        sup_r5 = float(seed_metrics["gold_supervised"]["R@5"].mean())
        sup_r10 = float(seed_metrics["gold_supervised"]["R@10"].mean())
        fam_r1 = float(m_fam["R@1"].mean())
        fam_r10 = float(m_fam["R@10"].mean())

        rec_r10 = (np.mean(r10s) - fam_r10) / max(sup_r10 - fam_r10, 1e-8)
        rec_r1 = (np.mean(r1s) - fam_r1) / max(sup_r1 - fam_r1, 1e-8)

        summary_rows.append({
            "retriever": ret_name,
            "fam_R@1": fam_r1, "fam_R@10": fam_r10,
            "zero_gold_R@1_mean": float(np.mean(r1s)), "zero_gold_R@1_std": float(np.std(r1s, ddof=1)),
            "zero_gold_R@5_mean": float(np.mean(r5s)), "zero_gold_R@5_std": float(np.std(r5s, ddof=1)),
            "zero_gold_R@10_mean": float(np.mean(r10s)), "zero_gold_R@10_std": float(np.std(r10s, ddof=1)),
            "zero_gold_MRR10_mean": float(np.mean(mrrs)), "zero_gold_MRR10_std": float(np.std(mrrs, ddof=1)),
            "gold_sup_R@1": sup_r1, "gold_sup_R@5": sup_r5, "gold_sup_R@10": sup_r10,
            "recovery_R@10_pct": float(rec_r10 * 100.0),
            "recovery_R@1_pct": float(rec_r1 * 100.0),
        })

    df = pd.DataFrame(rows)
    dfs = pd.DataFrame(summary_rows)
    df.to_csv(AUD / "p12_multiseed_and_sup_runs.csv", index=False, encoding="utf-8-sig")
    dfs.to_csv(AUD / "p12_multiseed_and_sup_summary.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P1-2：零 Gold 蒸馏 3 种子稳健性与同数据 Gold 有监督上界对照（Unseen-4,277）",
        "",
        "> 在完全相同的 `1,123` 条训练查询（`33,129` 对）和完全相同的 `BAAI/bge-reranker-base`（278M）结构与超参下，比较 **3 个独立随机种子（42/100/2026）的零 Gold 功能蒸馏** 与 **直接使用真实 Gold 标签微调的有监督上界**，统一在 `Unseen-4,277`（零元数据 `fam_pred_soft`）上评测。",
        "",
        "## 1. 3 种子均值 ± 标准差 vs 有监督上界汇总",
        "",
        "| 底座 | Stage 1 (`fam_pred_soft`) R@10 | **零 Gold 蒸馏 (3 seeds) R@1** | **零 Gold 蒸馏 (3 seeds) R@10** | Gold 有监督上界 R@1 / R@10 | **零 Gold 增量恢复率 (R@10)** |",
        "|---|---:|---|---|---|---:|",
    ]
    for _, r in dfs.iterrows():
        md.append(
            f"| `{r['retriever']}` | {r['fam_R@10']:.4f} | "
            f"**{r['zero_gold_R@1_mean']:.4f} ± {r['zero_gold_R@1_std']:.4f}** | "
            f"**{r['zero_gold_R@10_mean']:.4f} ± {r['zero_gold_R@10_std']:.4f}** | "
            f"{r['gold_sup_R@1']:.4f} / {r['gold_sup_R@10']:.4f} | "
            f"**{r['recovery_R@10_pct']:.1f}%** |"
        )

    md += [
        "",
        "## 2. 逐次运行明细",
        "",
        "| 底座 | Run | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs fam) | MRR@10 | fail@10 |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for _, r in df.iterrows():
        md.append(
            f"| `{r['retriever']}` | `{r['run']}` | "
            f"{r['R@1']:.4f} ({r['dR1_fam']:+.4f} {r['sig1']}) | "
            f"{r['R@5']:.4f} ({r['dR5_fam']:+.4f}) | "
            f"**{r['R@10']:.4f}** ({r['dR10_fam']:+.4f} {r['sig10']}) | "
            f"{r['MRR@10']:.4f} | {r['fail@10']:.1%} |"
        )

    out_md = AUD / "p12_multiseed_and_sup_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
