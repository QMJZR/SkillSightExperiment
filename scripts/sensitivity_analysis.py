#!/usr/bin/env python
"""P4-3 Part 1: Hyperparameter Sensitivity & Wide-Plateau Stability Analysis
on Strict Unseen Holdout 5,200 (Dense & SkillSight).

Sweeps w_fam in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0] x w_func in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
for the unified func_v3 signal (O(1) query profile + func_v2), demonstrating that gains hold
stably across a broad plateau rather than depending on brittle tuned weights.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from rerank import (
    compute_constraint_matrix,
    compute_executability_scores,
    compute_pred_api_cov_matrix,
    load_corpus,
    load_instances,
    load_pred_api_map,
    minmax_per_row,
)
from val_query_profile_o1 import AUD, LBL, SR, TOKEN_RE, per_query_metrics, score_profile_match


def main() -> None:
    t0 = time.time()
    print("[1/3] Loading corpus, instances, OOF families, and 5,400 O(1) profiles...", flush=True)
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    gold, qtext = load_instances(SR)
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    exec_scores = compute_executability_scores(corpus)
    pred_api_map = load_pred_api_map(AUD / "bc_predicted_apis_glm53flash.jsonl")

    ps = pd.read_csv(LBL / "pilot_sample.csv")
    ps["query_id"] = ps["query_id"].astype(str)
    val_set = set(ps[ps["split"] == "validation"]["query_id"])

    prof_map: Dict[str, dict] = {}
    for ln in (AUD / "sra5400_query_profiles_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok") and isinstance(o.get("profile"), dict):
                prof_map[str(o["query_id"])] = o["profile"]

    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]

    w_fams = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    w_funcs = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    rows = []

    print("[2/3] Sweeping 7x7 (w_fam, w_func) grid on Holdout 5,200...", flush=True)
    for ret_name, npz_path in [("Dense", LBL / "dense_top100_8k.npz"), ("SkillSight", AUD / "skillsight_top100.npz")]:
        d = np.load(npz_path, allow_pickle=True)
        qids = [str(q) for q in d["query_ids"]]
        tasks = np.array([str(t) for t in d["tasks"]])
        idx = d["indices"].astype(np.int32)
        raw = d["scores"].astype(np.float32)

        hold_mask = np.array([q not in val_set for q in qids], dtype=bool)
        h_qids = [q for q, m in zip(qids, hold_mask) if m]
        h_idx = idx[hold_mask]

        s_base = minmax_per_row(raw)[hold_mask]
        fam_oof = (oof_fam[idx] == tasks[:, None]).astype(np.float32)[hold_mask]

        bc_mask = (tasks == "bigcodebench")[:, None]
        exec_ind = np.where(bc_mask, (exec_scores[idx] > 0).astype(np.float32), 0.0).astype(np.float32)
        constr_mat, _ = compute_constraint_matrix(corpus, qids, qtext, idx)
        pred_api_mat = compute_pred_api_cov_matrix(corpus, qids, idx, pred_api_map)
        func_v2 = (exec_ind + constr_mat + pred_api_mat)[hold_mask]

        pmat = np.zeros((len(h_qids), h_idx.shape[1]), dtype=np.float32)
        for r, qid in enumerate(h_qids):
            prof = prof_map.get(qid)
            if not prof:
                continue
            for c in range(h_idx.shape[1]):
                si = int(h_idx[r, c])
                pmat[r, c] = score_profile_match(prof, skill_heads[si], skill_fulls[si], skill_toks[si])
        pmat_norm = minmax_per_row(pmat)

        # Unified functional score: pmat_norm + 0.3 * func_v2 (matches P3-1 ratio 0.5 vs 0.15)
        f_uni = pmat_norm + 0.3 * func_v2

        for wf in w_fams:
            for wu in w_funcs:
                sc = s_base + wf * fam_oof + wu * f_uni
                m = per_query_metrics(sc, h_idx, skill_ids, h_qids, gold)
                rows.append({
                    "retriever": ret_name,
                    "w_fam": wf,
                    "w_func": wu,
                    "R@1": float(m["R@1"].mean()),
                    "R@5": float(m["R@5"].mean()),
                    "R@10": float(m["R@10"].mean()),
                    "MRR@10": float(m["MRR@10"].mean()),
                    "fail@10": float(m["fail@10"].mean()),
                })
        print(f"      {ret_name} 49-grid finished ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(AUD / "sensitivity_grid_holdout5200.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P4-3（上）：多信号融合权重超参敏感性与宽平台稳定性分析（严格未见 Holdout 5,200）",
        "",
        "固定 `s_total = s_base + w_fam * family_oof + w_func * (prof_o1 + 0.3 * func_v2)`，在 7×7 网格上评估 Holdout 5,200 的 Macro R@10：",
        "",
    ]
    for ret_name in ("Dense", "SkillSight"):
        sub = df[df["retriever"] == ret_name]
        piv = sub.pivot(index="w_fam", columns="w_func", values="R@10")
        plateau = sub[(sub["w_fam"] >= 0.5) & (sub["w_func"] >= 0.2) & (sub["w_func"] <= 0.7)]
        base_r10 = float(sub[(sub["w_fam"] == 0.0) & (sub["w_func"] == 0.0)]["R@10"].iloc[0])
        md += [
            f"## {ret_name}（Holdout 5,200 基线 R@10 = `{base_r10:.4f}`）",
            "",
            f"- **宽平台区间**（`w_fam ∈ [0.5, 3.0]`, `w_func ∈ [0.2, 0.7]`，共 {len(plateau)} 组配置）："
            f"R@10 范围 **`[{plateau['R@10'].min():.4f}, {plateau['R@10'].max():.4f}]`**（极差仅 **`{(plateau['R@10'].max()-plateau['R@10'].min())*100:.2f}pp`**），"
            f"均值 **`{plateau['R@10'].mean():.4f}`**（稳定高出基线 `+{(plateau['R@10'].mean()-base_r10)*100:.2f}pp`）。",
            "",
            "| `w_fam \\ w_func` | " + " | ".join(f"{c:.1f}" for c in piv.columns) + " |",
            "|---:|" + "---:|" * len(piv.columns),
        ]
        for wf_v, row_s in piv.iterrows():
            md.append(f"| **{wf_v:.2f}** | " + " | ".join(f"{v:.4f}" for v in row_s.values) + " |")
        md.append("")

    out_md = AUD / "sensitivity_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}", flush=True)


if __name__ == "__main__":
    main()
