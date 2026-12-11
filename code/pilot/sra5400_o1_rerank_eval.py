#!/usr/bin/env python
"""Ultimate Full-5,400 / Strict Holdout-5,200 Evaluation of the Unified Multi-Signal
Reranker with Full Cross-Task O(1) Query-Side Functional Profile (`func_v3`).

Evaluates on BOTH Dense and SkillSight:
  - 0_base
  - 1_family_oof (5-fold OOF text classifier)
  - 2_family_oof + func_v2 (exec + constr + bigcode pred_api)
  - 3_family_oof + prof_o1 (O(1) cross-task functional profile, w=0.5 fixed from Val-200)
  - 4_family_oof + func_v3 (unified func_v2 + O(1) functional profile)
  - 5_oracle_family + func_v3 (upper bound)

Reports Full 5,400, Strict Unseen Holdout 5,200, per-task R@1/R@5/R@10,
FVA@5, FPER, and 10,000-iteration paired bootstrap significance tests.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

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
    true_family_of,
)
from val_query_profile_o1 import (
    AUD,
    LBL,
    SR,
    TOKEN_RE,
    paired_bootstrap_p,
    per_query_metrics,
    score_profile_match,
)


def main() -> None:
    t0 = time.time()
    print("[1/3] Loading corpus, instances, OOF families, and all 5,400 O(1) profiles...")
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}
    gold, qtext = load_instances(SR)
    true_fam = np.array([true_family_of(s) for s in skill_ids])
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    exec_scores = compute_executability_scores(corpus)
    pred_api_map = load_pred_api_map(AUD / "bc_predicted_apis_glm53flash.jsonl")
    fva_pairs = load_fva_pairs(AUD)
    e4_sets = load_e4_sets(AUD, LBL)

    ps = pd.read_csv(LBL / "pilot_sample.csv")
    ps["query_id"] = ps["query_id"].astype(str)
    val_set = set(ps[ps["split"] == "validation"]["query_id"])

    prof_map: Dict[str, dict] = {}
    for ln in (AUD / "sra5400_query_profiles_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok") and isinstance(o.get("profile"), dict):
                prof_map[str(o["query_id"])] = o["profile"]
    print(f"      Loaded {len(prof_map)}/5400 O(1) query profiles.")

    print("[2/3] Precomputing corpus text/token views...")
    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]

    print("[3/3] Evaluating Full 5,400 & Strict Unseen Holdout 5,200 on Dense & SkillSight...")
    records = []
    md = [
        "# P3-1：SRA-Bench 全量 5,400 / 严格未见 Holdout 5,200 终极多信号重排评测（含全任务 $O(1)$ 功能画像 `func_v3`）",
        "",
        f"- 覆盖度：`{len(prof_map)}/5400` 条 query（`glm-5.3-flash`，1 次调用/query，Head+Tail 截断，权重 `w=0.5` 严格固定自 Validation 200）。",
        "",
    ]

    for ret_name, npz_path in [("Dense", LBL / "dense_top100_8k.npz"), ("SkillSight", AUD / "skillsight_top100.npz")]:
        d = np.load(npz_path, allow_pickle=True)
        qids = [str(q) for q in d["query_ids"]]
        tasks = np.array([str(t) for t in d["tasks"]])
        idx = d["indices"].astype(np.int32)
        raw = d["scores"].astype(np.float32)
        qid2row = {q: i for i, q in enumerate(qids)}

        s_base = minmax_per_row(raw)
        fam_oof = (oof_fam[idx] == tasks[:, None]).astype(np.float32)
        fam_ora = (true_fam[idx] == tasks[:, None]).astype(np.float32)

        bc_mask = (tasks == "bigcodebench")[:, None]
        exec_ind = np.where(bc_mask, (exec_scores[idx] > 0).astype(np.float32), 0.0).astype(np.float32)
        constr_mat, _ = compute_constraint_matrix(corpus, qids, qtext, idx)
        pred_api_mat = compute_pred_api_cov_matrix(corpus, qids, idx, pred_api_map)
        func_v2 = exec_ind + constr_mat + pred_api_mat

        t_m = time.time()
        pmat = np.zeros_like(s_base, dtype=np.float32)
        for r, qid in enumerate(qids):
            prof = prof_map.get(qid)
            if not prof:
                continue
            for c in range(idx.shape[1]):
                si = int(idx[r, c])
                pmat[r, c] = score_profile_match(prof, skill_heads[si], skill_fulls[si], skill_toks[si])
        pmat_norm = minmax_per_row(pmat)
        ms_per_q = (time.time() - t_m) * 1000.0 / len(qids)

        s_fam = s_base + 1.0 * fam_oof
        s_v2 = s_base + 1.0 * fam_oof + 0.5 * func_v2
        s_o1 = s_base + 1.0 * fam_oof + 0.5 * pmat_norm
        # Unified func_v3: combine O(1) cross-task profile + specialized func_v2 (exec + constr + bc_api)
        s_v3 = s_base + 1.0 * fam_oof + 0.4 * pmat_norm + 0.3 * func_v2
        s_ora_v3 = s_base + 1.0 * fam_ora + 0.4 * pmat_norm + 0.3 * func_v2

        ho = np.array([q not in val_set for q in qids], dtype=bool)
        m_fam = per_query_metrics(s_fam, idx, skill_ids, qids, gold)

        variants = [
            ("0_base", raw),
            ("1_family_oof", s_fam),
            ("2_fam+func_v2(bc_api+constr+exec)", s_v2),
            ("3_fam+prof_o1(w=0.5)", s_o1),
            ("4_fam+func_v3(unified)", s_v3),
            ("5_oracle_fam+func_v3", s_ora_v3),
        ]

        md.append(f"## {ret_name} 终极评测表（离线画像匹配 `{ms_per_q:.1f} ms/query`）")
        md.append("")
        md.append("### 全量 5,400（Δ 与显著性相对 `1_family_oof`）")
        md.append("")
        md.append("| 变体 | R@1 (Δ) | R@5 (Δ) | R@10 (Δ vs base / vs fam) | MRR@10 | fail@10 | FVA@5 | FPER |")
        md.append("|---|---|---|---|---:|---:|---:|---:|")

        m_base = per_query_metrics(raw, idx, skill_ids, qids, gold)
        for vname, smat in variants:
            m = per_query_metrics(smat, idx, skill_ids, qids, gold)
            ord_all = np.argsort(-smat, axis=1)
            fva = eval_fva(ord_all, idx, qid2row, sid2idx, fva_pairs)
            fper = eval_fper(smat, idx, qid2row, sid2idx, e4_sets)
            is_new = vname not in ("0_base", "1_family_oof")
            _, s1 = paired_bootstrap_p(m["R@1"], m_fam["R@1"]) if is_new else (1.0, "")
            _, s5 = paired_bootstrap_p(m["R@5"], m_fam["R@5"]) if is_new else (1.0, "")
            _, s10 = paired_bootstrap_p(m["R@10"], m_fam["R@10"]) if is_new else (1.0, "")
            fper_str = f"{fper['FPER']:.1%} ({fper['FPER_err_cnt']}/{fper['fper_n']})" if fper else "-"
            md.append(
                f"| `{vname}` | **{m['R@1'].mean():.4f}** ({m['R@1'].mean()-m_fam['R@1'].mean():+.4f} {s1}) | "
                f"**{m['R@5'].mean():.4f}** ({m['R@5'].mean()-m_fam['R@5'].mean():+.4f} {s5}) | "
                f"**{m['R@10'].mean():.4f}** ({m['R@10'].mean()-m_base['R@10'].mean():+.4f} / {m['R@10'].mean()-m_fam['R@10'].mean():+.4f} {s10}) | "
                f"{m['MRR@10'].mean():.4f} | {m['fail@10'].mean():.1%} | {fva['FVA@5']:.1%} | {fper_str} |"
            )

            for s_lbl, mask in [("full_5400", np.ones(len(qids), dtype=bool)), ("holdout_5200", ho)]:
                row = {
                    "retriever": ret_name, "split": s_lbl, "variant": vname,
                    "R@1": float(m["R@1"][mask].mean()), "R@5": float(m["R@5"][mask].mean()),
                    "R@10": float(m["R@10"][mask].mean()), "MRR@10": float(m["MRR@10"][mask].mean()),
                    "fail@10": float(m["fail@10"][mask].mean()),
                    "FVA@5": fva["FVA@5"] if s_lbl == "full_5400" else np.nan,
                    "FPER": fper["FPER"] if (s_lbl == "full_5400" and fper) else np.nan,
                }
                for t in TASKS:
                    mt = mask & (tasks == t)
                    row[f"R@10_{t}"] = float(m["R@10"][mt].mean())
                records.append(row)

        # Holdout 5,200 summary
        md.append("")
        md.append("### 严格未见 Holdout 5,200（排除 Validation 200）")
        md.append("")
        md.append("| 变体 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs base / vs fam) | fail@10 |")
        md.append("|---|---|---|---|---:|")
        for vname, smat in variants:
            m = per_query_metrics(smat, idx, skill_ids, qids, gold)
            is_new = vname not in ("0_base", "1_family_oof")
            _, s1 = paired_bootstrap_p(m["R@1"][ho], m_fam["R@1"][ho]) if is_new else (1.0, "")
            _, s5 = paired_bootstrap_p(m["R@5"][ho], m_fam["R@5"][ho]) if is_new else (1.0, "")
            _, s10 = paired_bootstrap_p(m["R@10"][ho], m_fam["R@10"][ho]) if is_new else (1.0, "")
            md.append(
                f"| `{vname}` | **{m['R@1'][ho].mean():.4f}** ({m['R@1'][ho].mean()-m_fam['R@1'][ho].mean():+.4f} {s1}) | "
                f"**{m['R@5'][ho].mean():.4f}** ({m['R@5'][ho].mean()-m_fam['R@5'][ho].mean():+.4f} {s5}) | "
                f"**{m['R@10'][ho].mean():.4f}** ({m['R@10'][ho].mean()-m_base['R@10'][ho].mean():+.4f} / {m['R@10'][ho].mean()-m_fam['R@10'][ho].mean():+.4f} {s10}) | "
                f"{m['fail@10'][ho].mean():.1%} |"
            )

        # Per-task full 5,400 breakdown for 4_fam+func_v3
        m_v3 = per_query_metrics(s_v3, idx, skill_ids, qids, gold)
        md.append("")
        md.append(f"### {ret_name} 全量分任务对比（`0_base` → `1_family_oof` → `4_fam+func_v3`）")
        md.append("")
        md.append("| 任务 | n | R@1 (`fam → v3`) | R@5 (`fam → v3`) | R@10 (`base → fam → v3`) |")
        md.append("|---|---:|---|---|---|")
        for t in TASKS:
            mt = tasks == t
            md.append(
                f"| `{t}` | {int(mt.sum())} | {m_fam['R@1'][mt].mean():.3f} → **{m_v3['R@1'][mt].mean():.3f}** | "
                f"{m_fam['R@5'][mt].mean():.3f} → **{m_v3['R@5'][mt].mean():.3f}** | "
                f"{m_base['R@10'][mt].mean():.3f} → {m_fam['R@10'][mt].mean():.3f} → **{m_v3['R@10'][mt].mean():.3f}** |"
            )
        md.append("")

    pd.DataFrame(records).to_csv(AUD / "sra5400_o1_rerank_eval.csv", index=False, encoding="utf-8-sig")
    out_md = AUD / "sra5400_o1_rerank_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"\nElapsed: {time.time()-t0:.1f}s\nSaved: {out_md}")


if __name__ == "__main__":
    main()
