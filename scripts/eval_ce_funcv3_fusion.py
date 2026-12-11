#!/usr/bin/env python
"""P5-1a: Complementarity & Safety Evaluation of Distilled Cross-Encoder + func_v3
on Strict Unseen-4,277 (and FVA@5 / FPER across E4 & FVA subsets).

Compares on Unseen-4,277 (4,277 queries strictly unseen during distillation):
  - 0_base
  - 1_family_oof
  - 2_fam + func_v3 (1 LLM call/query)
  - 3_fam + bge_distilled (0 LLM calls/query)
  - 4_fam + func_v3 + bge_distilled (hybrid upper bound)
Also checks FVA@5 and FPER on the overlap of FVA/E4 queries in Unseen-4,277 (and
reports exact counts).
"""
from __future__ import annotations

import gzip
import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from rerank import (
    TASKS,
    compute_constraint_matrix,
    compute_executability_scores,
    compute_pred_api_cov_matrix,
    eval_fper,
    eval_fva,
    load_corpus,
    load_e4_sets,
    load_fva_pairs,
    load_instances,
    load_pred_api_map,
    minmax_per_row,
)
from val_query_profile_o1 import AUD, LBL, SR, TOKEN_RE, paired_bootstrap_p, per_query_metrics, score_profile_match


def main() -> None:
    pkg_path = AUD / "ce_distill_pkg" / "ce_distill_data.json.gz"
    npz_path = AUD / "ce_distill_pkg" / "ce_bge_base_unseen4200_scores.npz"

    with gzip.open(pkg_path, "rt", encoding="utf-8") as fh:
        pkg = json.load(fh)
    unseen_set = set(pkg["eval_unseen_qids"])

    sc_npz = np.load(npz_path, allow_pickle=True)
    dist_map: Dict[Tuple[str, int], float] = {
        (str(q), int(si)): float(d)
        for q, si, d in zip(sc_npz["qids"], sc_npz["sis"], sc_npz["dist_scores"])
    }

    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}
    gold, qtext = load_instances(SR)
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    exec_scores = compute_executability_scores(corpus)
    pred_api_map = load_pred_api_map(AUD / "bc_predicted_apis_glm53flash.jsonl")
    fva_pairs = load_fva_pairs(AUD)
    e4_sets = load_e4_sets(AUD, LBL)

    # Filter FVA & E4 to strictly unseen queries
    fva_unseen = [x for x in fva_pairs if x[0] in unseen_set]
    e4_unseen = [x for x in e4_sets if x["query_id"] in unseen_set]
    print(f"[Info] FVA pairs in Unseen-4,277: {len(fva_unseen)}/{len(fva_pairs)}; E4 pairs in Unseen-4,277: {len(e4_unseen)}/{len(e4_sets)}", flush=True)

    prof_map: Dict[str, dict] = {}
    for ln in (AUD / "sra5400_query_profiles_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok") and isinstance(o.get("profile"), dict):
                prof_map[str(o["query_id"])] = o["profile"]

    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]

    rows = []
    task_rows = []

    for ret_name, r_npz, wf in [
        ("Dense", LBL / "dense_top100_8k.npz", 1.0),
        ("SkillSight", AUD / "skillsight_top100.npz", 2.0),
    ]:
        d = np.load(r_npz, allow_pickle=True)
        qids = [str(q) for q in d["query_ids"]]
        tasks = np.array([str(t) for t in d["tasks"]])
        idx = d["indices"].astype(np.int32)
        raw = d["scores"].astype(np.float32)

        sel = np.array([i for i, q in enumerate(qids) if q in unseen_set], dtype=np.int32)
        sqids = [qids[i] for i in sel]
        stasks = tasks[sel]
        sidx = idx[sel]
        sraw = raw[sel]
        qid2row = {q: i for i, q in enumerate(sqids)}

        s_base = minmax_per_row(sraw)
        fam_oof = (oof_fam[sidx] == stasks[:, None]).astype(np.float32)
        s_fam = s_base + wf * fam_oof

        bc_mask = (stasks == "bigcodebench")[:, None]
        exec_ind = np.where(bc_mask, (exec_scores[sidx] > 0).astype(np.float32), 0.0).astype(np.float32)
        constr_mat, _ = compute_constraint_matrix(corpus, sqids, qtext, sidx)
        pred_api_mat = compute_pred_api_cov_matrix(corpus, sqids, sidx, pred_api_map)
        func_v2 = exec_ind + constr_mat + pred_api_mat

        pmat = np.zeros_like(s_base, dtype=np.float32)
        for r, qid in enumerate(sqids):
            prof = prof_map.get(qid)
            if not prof:
                continue
            for c in range(sidx.shape[1]):
                si = int(sidx[r, c])
                pmat[r, c] = score_profile_match(prof, skill_heads[si], skill_fulls[si], skill_toks[si])
        pmat_norm = minmax_per_row(pmat)
        s_v3 = s_fam + 0.5 * pmat_norm + 0.15 * func_v2

        # Distilled CE on Top-20 of s_fam
        ord_fam = np.argsort(-s_fam, axis=1)
        dist_mat = np.full_like(s_fam, -1e9, dtype=np.float32)
        top20 = np.zeros_like(s_fam, dtype=bool)
        for r, qid in enumerate(sqids):
            for pos in range(20):
                c = int(ord_fam[r, pos])
                top20[r, c] = True
                dist_mat[r, c] = dist_map.get((qid, int(sidx[r, c])), 0.0)
        dist_n = np.zeros_like(s_fam, dtype=np.float32)
        for r in range(len(sqids)):
            m = top20[r]
            vals = dist_mat[r, m]
            lo, hi = float(vals.min()), float(vals.max())
            dist_n[r, m] = (vals - lo) / (hi - lo) if hi - lo > 1e-8 else 0.5
        t20_b = np.where(top20, 5.0, 0.0).astype(np.float32)

        s_ce = s_fam + t20_b + 0.5 * dist_n
        # Hybrid: full Top-100 func_v3 + Top-20 distilled CE refinement (no hard Top-20 cutoff!)
        s_hyb = s_v3 + 0.5 * dist_n

        m_fam = per_query_metrics(s_fam, sidx, skill_ids, sqids, gold)
        m_v3 = per_query_metrics(s_v3, sidx, skill_ids, sqids, gold)

        configs = [
            ("1_family_oof", s_fam),
            ("2_fam+func_v3 (1 LLM)", s_v3),
            ("3_fam+bge_distilled (0 LLM)", s_ce),
            ("4_fam+func_v3+bge_distilled (Hybrid)", s_hyb),
        ]
        for cname, smat in configs:
            m = per_query_metrics(smat, sidx, skill_ids, sqids, gold)
            fva_res = eval_fva(np.argsort(-smat, axis=1), sidx, qid2row, sid2idx, fva_unseen)
            fper_res = eval_fper(smat, sidx, qid2row, sid2idx, e4_unseen)
            fva_r, fva_n = fva_res.get("FVA@5", float("nan")), fva_res.get("fva_n", 0)
            fper_r, fper_n = fper_res.get("FPER", float("nan")), fper_res.get("fper_n", 0)
            row = {
                "retriever": ret_name, "config": cname,
                "R@1": float(m["R@1"].mean()), "R@5": float(m["R@5"].mean()),
                "R@10": float(m["R@10"].mean()), "MRR@10": float(m["MRR@10"].mean()),
                "fail@10": float(m["fail@10"].mean()),
                "FVA@5": fva_r, "FVA_n": fva_n, "FPER": fper_r, "FPER_n": fper_n,
            }
            if cname.startswith(("2_", "3_", "4_")):
                _, sg1 = paired_bootstrap_p(m["R@1"], m_fam["R@1"])
                _, sg5 = paired_bootstrap_p(m["R@5"], m_fam["R@5"])
                _, sg10 = paired_bootstrap_p(m["R@10"], m_fam["R@10"])
                row.update({
                    "dR1_fam": float((m["R@1"] - m_fam["R@1"]).mean()), "sig1_fam": sg1,
                    "dR5_fam": float((m["R@5"] - m_fam["R@5"]).mean()), "sig5_fam": sg5,
                    "dR10_fam": float((m["R@10"] - m_fam["R@10"]).mean()), "sig10_fam": sg10,
                })
            if cname.startswith("4_"):
                _, sg1v = paired_bootstrap_p(m["R@1"], m_v3["R@1"])
                _, sg5v = paired_bootstrap_p(m["R@5"], m_v3["R@5"])
                _, sg10v = paired_bootstrap_p(m["R@10"], m_v3["R@10"])
                row.update({
                    "dR1_v3": float((m["R@1"] - m_v3["R@1"]).mean()), "sig1_v3": sg1v,
                    "dR5_v3": float((m["R@5"] - m_v3["R@5"]).mean()), "sig5_v3": sg5v,
                    "dR10_v3": float((m["R@10"] - m_v3["R@10"]).mean()), "sig10_v3": sg10v,
                })
            rows.append(row)

        # Per-task breakdown of 1_fam vs 2_v3 vs 3_ce vs 4_hyb
        m_ce = per_query_metrics(s_ce, sidx, skill_ids, sqids, gold)
        m_hyb = per_query_metrics(s_hyb, sidx, skill_ids, sqids, gold)
        for tk in TASKS:
            mask = stasks == tk
            task_rows.append({
                "retriever": ret_name, "task": tk, "n": int(mask.sum()),
                "fam_R10": float(m_fam["R@10"][mask].mean()),
                "v3_R10": float(m_v3["R@10"][mask].mean()),
                "ce_R10": float(m_ce["R@10"][mask].mean()),
                "hyb_R10": float(m_hyb["R@10"][mask].mean()),
                "fam_R1": float(m_fam["R@1"][mask].mean()),
                "v3_R1": float(m_v3["R@1"][mask].mean()),
                "ce_R1": float(m_ce["R@1"][mask].mean()),
                "hyb_R1": float(m_hyb["R@1"][mask].mean()),
            })

    df = pd.DataFrame(rows)
    dft = pd.DataFrame(task_rows)
    df.to_csv(AUD / "ce_funcv3_fusion_unseen4277.csv", index=False, encoding="utf-8-sig")
    dft.to_csv(AUD / "ce_funcv3_fusion_per_task.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P5-1a：蒸馏 Cross-Encoder 与 `func_v3` 互补融合及 FVA@5 / FPER 评测（Unseen-4,277）",
        "",
        "| 底座 | 配置 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs fam) | fail@10 | FVA@5 | FPER |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        fva_s = f"{r['FVA@5']:.1%} ({int(r['FVA_n'])})" if pd.notna(r["FVA@5"]) and r["FVA_n"] > 0 else "-"
        fper_s = f"{r['FPER']:.1%} ({int(r['FPER_n'])})" if pd.notna(r["FPER"]) and r["FPER_n"] > 0 else "-"
        if r["config"].startswith("1_"):
            md.append(f"| `{r['retriever']}` | `{r['config']}` | {r['R@1']:.4f} | {r['R@5']:.4f} | {r['R@10']:.4f} | {r['fail@10']:.1%} | {fva_s} | {fper_s} |")
        else:
            md.append(
                f"| `{r['retriever']}` | **`{r['config']}`** | "
                f"**{r['R@1']:.4f}** ({r['dR1_fam']:+.4f} {r['sig1_fam']}) | "
                f"**{r['R@5']:.4f}** ({r['dR5_fam']:+.4f} {r['sig5_fam']}) | "
                f"**{r['R@10']:.4f}** ({r['dR10_fam']:+.4f} {r['sig10_fam']}) | "
                f"{r['fail@10']:.1%} | {fva_s} | {fper_s} |"
            )
    md += [
        "",
        "## 分任务拆解（Unseen-4,277，R@10：`fam` → `func_v3` vs `Distilled CE` vs `Hybrid`）",
        "",
        "| 底座 | 任务 | n | fam R@10 | func_v3 R@10 | Distilled CE R@10 | Hybrid R@10 | fam→Hybrid R@1 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in dft.iterrows():
        md.append(
            f"| `{r['retriever']}` | `{r['task']}` | {int(r['n'])} | "
            f"{r['fam_R10']:.4f} | {r['v3_R10']:.4f} | {r['ce_R10']:.4f} | **{r['hyb_R10']:.4f}** | "
            f"{r['fam_R1']:.4f}→**{r['hyb_R1']:.4f}** |"
        )

    out_md = AUD / "ce_funcv3_fusion_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
