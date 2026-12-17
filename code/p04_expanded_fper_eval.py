#!/usr/bin/env python
"""P0-4: Expanded 100% Human-Verified Hard-Negative FPER Benchmark
(Expanding E4 from n=16/17 to ~90-110 queries / 150+ pairs) with Wilson 95% CI
and Exact Two-Sided McNemar Significance Tests.

Aggregates ALL human-verified (author-verified) FM & Valid/Gold pairs across:
  1. Pilot 100 audit (`fm_taxonomy_pilot75.csv` + `annotation_pilot_key.csv`)
  2. Validation 200 candidate audit (`human_labels_corrected.csv` + `annotation_validation_key.csv`)
  3. Validation 200 uncandidate audit (`LAB105` + `annotation_validation_key.csv`)
  4. Original E4 hard-negative audit (`pilot500_e4_hardneg_*.xlsx`)

Evaluates across Dense and SkillSight for:
  - 0_base
  - 1_family_oof (pred t_q & given t_q)
  - 2_fam+func_v2
  - 3_fam+func_v3
  - 4_fam+CE_bge_base (on Unseen-4,277 subset)
  - 5_fam+CE_v2_m3 (on Unseen-4,277 subset)
  - 6_Hybrid_func_v3+CE_bge_base (on Unseen-4,277 subset)
Reports both Query-level FPER and Pair-level FPER, Overall and Same-Family-Only,
with exact McNemar p-values vs 1_family_oof and 95% Wilson CIs.
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths_cfg import AUD, BASE, LAB105, LBL, SR
from rerank import (
    compute_constraint_matrix,
    compute_executability_scores,
    compute_pred_api_cov_matrix,
    load_corpus,
    load_e4_sets,
    load_fva_pairs,
    load_instances,
    load_pred_api_map,
    minmax_per_row,
    true_family_of,
)
from val_query_profile_o1 import TOKEN_RE, score_profile_match


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(err_a: np.ndarray, err_b: np.ndarray) -> Tuple[float, int, int]:
    """Exact two-sided McNemar test comparing binary error vectors a vs b."""
    b01 = int(((err_a == 0) & (err_b == 1)).sum())  # a fixes b's error
    b10 = int(((err_a == 1) & (err_b == 0)).sum())  # a breaks b's correct
    n = b01 + b10
    if n == 0:
        return 1.0, b01, b10
    p = float(binomtest(min(b01, b10), n=n, p=0.5, alternative="two-sided").pvalue)
    return p, b01, b10


def sig_star(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def build_expanded_fper_sets(gold: Dict[str, Set[str]]) -> List[dict]:
    q_fm: Dict[str, Set[str]] = defaultdict(set)
    q_val: Dict[str, Set[str]] = defaultdict(set)
    q_src: Dict[str, Set[str]] = defaultdict(set)

    # 1. Pilot 75 FM
    pkey = pd.read_csv(LBL / "annotation_pilot_key.csv")
    p_map = dict(zip(pkey["pair_id"].astype(str), zip(pkey["query_id"].astype(str), pkey["skill_id"].astype(str))))
    p75 = pd.read_csv(AUD / "fm_taxonomy_pilot75.csv")
    for pid in p75["pair_id"].astype(str):
        if pid in p_map:
            qid, sid = p_map[pid]
            q_fm[qid].add(sid)
            q_src[qid].add("pilot75")

    # 2. Validation candidate audit (`human_labels_corrected.csv`)
    vkey = pd.read_csv(LBL / "annotation_validation_key.csv")
    v_map = dict(zip(vkey["pair_id"].astype(str), zip(vkey["query_id"].astype(str), vkey["skill_id"].astype(str))))
    corr = pd.read_csv(AUD / "human_labels_corrected.csv")
    for _, r in corr.iterrows():
        pid = str(r["pair_id"])
        if pid not in v_map:
            continue
        qid, sid = v_map[pid]
        if str(r["fm"]).strip().lower() == "yes":
            q_fm[qid].add(sid)
            q_src[qid].add("val_cand")
        if str(r["human_status"]).strip().lower() == "valid":
            q_val[qid].add(sid)

    # 3. Validation uncandidate audit (`LAB105`)
    lab = pd.read_excel(LAB105)
    for _, r in lab.iterrows():
        pid = str(r["pair_id"])
        if pid not in v_map:
            continue
        qid, sid = v_map[pid]
        if str(r["fm"]).strip().lower() == "yes":
            q_fm[qid].add(sid)
            q_src[qid].add("val_uncand")
        if str(r["human_status"]).strip().lower() == "valid":
            q_val[qid].add(sid)

    # 4. Original E4 hard-negative sets
    for item in load_e4_sets(AUD, LBL):
        qid = item["query_id"]
        q_fm[qid].update(item["fm"])
        q_val[qid].update(item["valid"])
        q_src[qid].add("e4")

    # 5. Add FVA valid skills & benchmark gold skills
    for qid, sid in load_fva_pairs(AUD):
        q_val[qid].add(sid)

    out = []
    for qid in sorted(q_fm.keys()):
        fms = set(q_fm[qid])
        vals = set(gold.get(qid, set())) | set(q_val.get(qid, set()))
        vals -= fms
        if fms and vals:
            out.append({
                "query_id": qid,
                "fm": fms,
                "valid": vals,
                "sources": sorted(q_src[qid]),
            })
    return out


def eval_fper_detailed(
    score_mat: np.ndarray,
    idx: np.ndarray,
    qid2row: Dict[str, int],
    sid2idx: Dict[str, int],
    sets: List[dict],
    same_family_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Returns (q_errs, q_margins, pair_errs, pair_margins, active_qids)."""
    q_errs, q_margs, p_errs, p_margs, aqids = [], [], [], [], []
    for item in sets:
        qid = item["query_id"]
        r = qid2row.get(qid)
        if r is None:
            continue
        cand_map = {int(idx[r, c]): float(score_mat[r, c]) for c in range(idx.shape[1])}
        val_items = [(s, cand_map[sid2idx[s]]) for s in item["valid"] if s in sid2idx and sid2idx[s] in cand_map]
        fm_items = [(s, cand_map[sid2idx[s]]) for s in item["fm"] if s in sid2idx and sid2idx[s] in cand_map]
        if same_family_only:
            vfams = {true_family_of(s) for s, _ in val_items}
            fm_items = [(s, sc) for s, sc in fm_items if true_family_of(s) in vfams]
        if not val_items or not fm_items:
            continue
        best_val = max(sc for _, sc in val_items)
        best_fm = max(sc for _, sc in fm_items)
        q_errs.append(1 if best_fm > best_val else 0)
        q_margs.append(best_val - best_fm)
        aqids.append(qid)
        for vs, vsc in val_items:
            vf = true_family_of(vs)
            for fs, fsc in fm_items:
                if same_family_only and true_family_of(fs) != vf:
                    continue
                p_errs.append(1 if fsc > vsc else 0)
                p_margs.append(vsc - fsc)
    return (
        np.array(q_errs, dtype=np.int32),
        np.array(q_margs, dtype=np.float32),
        np.array(p_errs, dtype=np.int32),
        np.array(p_margs, dtype=np.float32),
        aqids,
    )


def main() -> None:
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}
    gold, qtext = load_instances(SR)
    oof_sfam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    exec_scores = compute_executability_scores(corpus)
    pred_api_map = load_pred_api_map(AUD / "bc_predicted_apis_glm53flash.jsonl")

    prof_map: Dict[str, dict] = {}
    for ln in (AUD / "sra5400_query_profiles_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok") and isinstance(o.get("profile"), dict):
                prof_map[str(o["query_id"])] = o["profile"]

    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]

    # Load Unseen-4,277 & Distilled CE scores
    with gzip.open(AUD / "ce_distill_pkg" / "ce_distill_data.json.gz", "rt", encoding="utf-8") as fh:
        pkg = json.load(fh)
    unseen_set = set(pkg["eval_unseen_qids"])

    from p02_unified_unseen4277_master import load_merged_ce_maps
    _, ce_base_map, _, ce_m3_map = load_merged_ce_maps()
    oof_q_probs = np.load(AUD / "_oof_pred_query_probs_5fold.npy").astype(np.float32)
    q_classes = np.load(AUD / "_oof_pred_query_classes.npy", allow_pickle=True).astype(str).tolist()
    sfam_to_6 = {c: i for i, c in enumerate(q_classes)}
    oof_s6 = np.array([sfam_to_6.get(f, -1) for f in oof_sfam], dtype=np.int32)
    ind_p = AUD / "_inductive_pred_query_probs.npy"
    ind_q_probs = np.load(ind_p).astype(np.float32) if ind_p.exists() else oof_q_probs
    ind_q_pred = np.array([q_classes[j] for j in np.argmax(ind_q_probs, axis=1)])

    exp_sets = build_expanded_fper_sets(gold)
    unseen_sets = [x for x in exp_sets if x["query_id"] in unseen_set]
    print(f"[P0-4] Expanded human-verified FM sets: total={len(exp_sets)} queries, in Unseen-4,277={len(unseen_sets)} queries", flush=True)

    # Save the expanded benchmark list for transparency
    pd.DataFrame([
        {"query_id": x["query_id"], "n_fm": len(x["fm"]), "n_valid": len(x["valid"]), "in_unseen4277": x["query_id"] in unseen_set, "sources": "+".join(x["sources"])}
        for x in exp_sets
    ]).to_csv(AUD / "p04_expanded_fper_benchmark.csv", index=False, encoding="utf-8-sig")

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
        qid2row = {q: i for i, q in enumerate(qids)}

        s_base = minmax_per_row(raw)
        cs6 = oof_s6[idx]
        fam_soft = np.zeros_like(s_base, dtype=np.float32)
        vm = cs6 >= 0
        rids = np.broadcast_to(np.arange(len(qids))[:, None], idx.shape)
        fam_soft[vm] = oof_q_probs[rids[vm], cs6[vm]]
        s_fam = s_base + wf * fam_soft

        bc_mask = (ind_q_pred == "bigcodebench")[:, None]
        exec_ind = np.where(bc_mask, (exec_scores[idx] > 0).astype(np.float32), 0.0).astype(np.float32)
        constr_mat, _ = compute_constraint_matrix(corpus, qids, qtext, idx)
        pred_api_mat = np.where(bc_mask, compute_pred_api_cov_matrix(corpus, qids, idx, pred_api_map), 0.0).astype(np.float32)
        func_v2 = exec_ind + constr_mat + pred_api_mat
        s_v2 = s_fam + 0.5 * func_v2

        # Compute O(1) profile match only on expanded-FPER rows (fast!)
        rel_rows = sorted({qid2row[x["query_id"]] for x in exp_sets if x["query_id"] in qid2row})
        pmat_norm = np.zeros_like(s_base, dtype=np.float32)
        for r in rel_rows:
            prof = prof_map.get(qids[r])
            if not prof:
                continue
            vals = np.array([score_profile_match(prof, skill_heads[int(idx[r, c])], skill_fulls[int(idx[r, c])], skill_toks[int(idx[r, c])]) for c in range(idx.shape[1])], dtype=np.float32)
            lo, hi = float(vals.min()), float(vals.max())
            pmat_norm[r] = (vals - lo) / (hi - lo) if hi - lo > 1e-8 else 0.5
        s_v3 = s_fam + 0.5 * pmat_norm + 0.15 * func_v2

        # Build CE matrices on Top-20 of s_fam for Unseen rows
        ord_fam = np.argsort(-s_fam, axis=1)

        def build_ce_mat(cmap: Dict[Tuple[str, int], float]) -> Tuple[np.ndarray, np.ndarray]:
            dn = np.zeros_like(s_fam, dtype=np.float32)
            t20 = np.zeros_like(s_fam, dtype=bool)
            for r in rel_rows:
                qid = qids[r]
                if qid not in unseen_set:
                    continue
                hcols, hvals = [], []
                for pos in range(20):
                    c = int(ord_fam[r, pos])
                    t20[r, c] = True
                    k = (qid, int(idx[r, c]))
                    if k in cmap:
                        hcols.append(c)
                        hvals.append(cmap[k])
                if hvals:
                    arr = np.array(hvals, dtype=np.float32)
                    lo, hi = float(arr.min()), float(arr.max())
                    normed = (arr - lo) / (hi - lo) if hi - lo > 1e-8 else np.full_like(arr, 0.5)
                    for c, v in zip(hcols, normed):
                        dn[r, c] = v
            t20_b = np.where(t20, 5.0, 0.0).astype(np.float32)
            return s_fam + t20_b + 0.5 * dn, s_v3 + 0.5 * dn

        s_ce_base, s_hyb_base = build_ce_mat(ce_base_map)
        s_ce_m3, s_hyb_m3 = build_ce_mat(ce_m3_map)

        # Scope 1 & 2: Full Expanded Set (All & Same-Family Only) for non-CE methods
        for scope_name, use_sets, sf_only, cfg_list in [
            ("Full_Expanded_All", exp_sets, False, [
                ("0_base", s_base),
                ("1_family_oof", s_fam),
                ("2_fam+func_v2", s_v2),
                ("3_fam+func_v3", s_v3),
            ]),
            ("Full_Expanded_SameFamily", exp_sets, True, [
                ("0_base", s_base),
                ("1_family_oof", s_fam),
                ("2_fam+func_v2", s_v2),
                ("3_fam+func_v3", s_v3),
            ]),
            ("Unseen4277_Expanded_All", unseen_sets, False, [
                ("0_base", s_base),
                ("1_family_oof", s_fam),
                ("2_fam+func_v2", s_v2),
                ("3_fam+func_v3", s_v3),
                ("4_fam+CE_bge_base", s_ce_base),
                ("5_fam+CE_v2_m3", s_ce_m3),
                ("6_Hybrid_v3+CE_base", s_hyb_base),
                ("7_Hybrid_v3+CE_m3", s_hyb_m3),
            ]),
            ("Unseen4277_SameFamily", unseen_sets, True, [
                ("0_base", s_base),
                ("1_family_oof", s_fam),
                ("2_fam+func_v2", s_v2),
                ("3_fam+func_v3", s_v3),
                ("4_fam+CE_bge_base", s_ce_base),
                ("5_fam+CE_v2_m3", s_ce_m3),
                ("6_Hybrid_v3+CE_base", s_hyb_base),
                ("7_Hybrid_v3+CE_m3", s_hyb_m3),
            ]),
        ]:
            ref_qe, _, ref_pe, _, _ = eval_fper_detailed(s_fam, idx, qid2row, sid2idx, use_sets, sf_only)
            base_qe, _, base_pe, _, _ = eval_fper_detailed(s_base, idx, qid2row, sid2idx, use_sets, sf_only)
            for cname, smat in cfg_list:
                qe, qm, pe, pm, _ = eval_fper_detailed(smat, idx, qid2row, sid2idx, use_sets, sf_only)
                nq, kq = len(qe), int(qe.sum())
                np_, kp = len(pe), int(pe.sum())
                qlo, qhi = wilson(kq, nq)
                plo, phi = wilson(kp, np_)
                pq_fam, b01_q, b10_q = mcnemar_exact(qe, ref_qe)
                pp_fam, b01_p, b10_p = mcnemar_exact(pe, ref_pe)
                pq_base, _, _ = mcnemar_exact(qe, base_qe)
                rows.append({
                    "retriever": ret_name,
                    "scope": scope_name,
                    "config": cname,
                    "q_n": nq, "q_err": kq, "q_FPER": kq / nq if nq else float("nan"),
                    "q_ci_lo": qlo, "q_ci_hi": qhi, "q_margin": float(qm.mean()) if nq else float("nan"),
                    "q_p_vs_fam": pq_fam, "q_sig_vs_fam": sig_star(pq_fam), "q_fix_break": f"+{b01_q}/-{b10_q}",
                    "q_p_vs_base": pq_base, "q_sig_vs_base": sig_star(pq_base),
                    "p_n": np_, "p_err": kp, "p_FPER": kp / np_ if np_ else float("nan"),
                    "p_ci_lo": plo, "p_ci_hi": phi, "p_margin": float(pm.mean()) if np_ else float("nan"),
                    "p_p_vs_fam": pp_fam, "p_sig_vs_fam": sig_star(pp_fam), "p_fix_break": f"+{b01_p}/-{b10_p}",
                })

    df = pd.DataFrame(rows)
    df.to_csv(AUD / "p04_expanded_fper_summary.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P0-4：扩充版 100% 人工核验硬负例 FPER 评测（Wilson 95% CI + 精确 McNemar 检验）",
        "",
        f"> 整合 Pilot-100（75 FM）+ Val-200 候选审计 + Val-200 无候选审计 + 原 E4 硬负例的全部人工确认 FM 与 Valid/Gold 配对，将评测规模由原 `n=16/17` 扩充至 **{len(exp_sets)} 条独立 query**（严格未见子集 `{len(unseen_sets)}` 条）。",
        "> 同时报告**Query 级 FPER**（`max(FM) > max(Valid)`）与**Pair 级 FPER**（每对 `(Valid, FM)` 倒置率），并区分**全配对**与**严格同族配对**（排除 Stage 1 跨族因素，纯测 Stage 2 功能区分力）。",
        "",
    ]
    for scope in ["Full_Expanded_All", "Full_Expanded_SameFamily", "Unseen4277_Expanded_All", "Unseen4277_SameFamily"]:
        sub = df[df["scope"] == scope]
        md += [
            f"## {scope}",
            "",
            "| 底座 | 配置 | Query FPER (err/n) [95% CI] | vs fam (McNemar) | Pair FPER (err/n) [95% CI] | Pair vs fam | Mean Margin |",
            "|---|---|---|---|---|---|---:|",
        ]
        for _, r in sub.iterrows():
            q_s = f"**{r['q_FPER']:.1%}** ({int(r['q_err'])}/{int(r['q_n'])}) [{r['q_ci_lo']:.1%}, {r['q_ci_hi']:.1%}]"
            p_s = f"**{r['p_FPER']:.1%}** ({int(r['p_err'])}/{int(r['p_n'])}) [{r['p_ci_lo']:.1%}, {r['p_ci_hi']:.1%}]"
            qm_s = "-" if r["config"] == "1_family_oof" else f"{r['q_fix_break']} (p={r['q_p_vs_fam']:.4f} {r['q_sig_vs_fam']})"
            pm_s = "-" if r["config"] == "1_family_oof" else f"{r['p_fix_break']} (p={r['p_p_vs_fam']:.4f} {r['p_sig_vs_fam']})"
            md.append(f"| `{r['retriever']}` | `{r['config']}` | {q_s} | {qm_s} | {p_s} | {pm_s} | {r['q_margin']:+.4f} |")
        md.append("")

    out_md = AUD / "p04_expanded_fper_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
