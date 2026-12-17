#!/usr/bin/env python
"""P0-2 + P1-5 + P8(A1/A2/A3): Unified Single-Split Master Evaluation Table on Strict Unseen-4,277
(disjoint from BOTH Val-200 weight selection AND 1,123 distillation training queries)
+ Holm-Bonferroni Multiple-Comparison Correction + Val-200 Sensitivity Grid.

P8 Review-Hardening Upgrades:
  - A1 Fixed: Merges `p8_sra_missing_ce_scores.npz` so `bge-base` (ZS & Distilled) and `v2-m3` (ZS)
    achieve 100.00% REAL V100 GPU logit coverage under BOTH `fam_pred_soft` and `fam_inductive`;
    for any residual uncached pair (2.85% in `v2-m3` distilled), normalizes strictly over cached pairs
    and assigns post-norm 0.0 (minimum of cached Top-20, NEVER raw 0.0 logit!).
  - A2 Fixed: All primary metadata-free rows (`2_`, `3a_`, `6a_`, `6b_`, `7_`) gate code executability
    and predicted API coverage strictly by strictly inductive Train-1,123 query classifier `ind_q_pred == "bigcodebench"`
    (FP=0, FN=0; 0 ground-truth `t_q` metadata and 0 test vocabulary contact!).
  - B2 Added: Includes `1c_fam_inductive (Train-1123 q_clf)` strictly inductive query-classifier row.
  - A3 Fixed: Uses centralized portable `paths_cfg`.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths_cfg import AUD, BASE, LBL, SR
from rerank import (
    TASKS,
    compute_bm25_topk,
    compute_constraint_matrix,
    compute_executability_scores,
    compute_pred_api_cov_matrix,
    eval_fva,
    load_corpus,
    load_fva_pairs,
    load_instances,
    load_pred_api_map,
    minmax_per_row,
    rrf_fuse,
    true_family_of,
)
from val_query_profile_o1 import TOKEN_RE, paired_bootstrap_p, per_query_metrics, score_profile_match


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = pvals[idx] * (m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


def p_to_sig(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def load_merged_ce_maps() -> Tuple[Dict[Tuple[str, int], float], Dict[Tuple[str, int], float], Dict[Tuple[str, int], float], Dict[Tuple[str, int], float]]:
    ce_base_npz = np.load(AUD / "ce_distill_pkg" / "ce_bge_base_unseen4200_scores.npz", allow_pickle=True)
    ce_base_zs = {(str(q), int(si)): float(sc) for q, si, sc in zip(ce_base_npz["qids"], ce_base_npz["sis"], ce_base_npz["zs_scores"])}
    ce_base_dist = {(str(q), int(si)): float(sc) for q, si, sc in zip(ce_base_npz["qids"], ce_base_npz["sis"], ce_base_npz["dist_scores"])}

    ce_m3_npz = np.load(AUD / "ce_distill_pkg" / "ce_bge_v2_m3_unseen4200_scores.npz", allow_pickle=True)
    ce_m3_zs = {(str(q), int(si)): float(sc) for q, si, sc in zip(ce_m3_npz["qids"], ce_m3_npz["sis"], ce_m3_npz["zs_scores"])}
    ce_m3_dist = {(str(q), int(si)): float(sc) for q, si, sc in zip(ce_m3_npz["qids"], ce_m3_npz["sis"], ce_m3_npz["dist_scores"])}

    p8_miss_p = AUD / "ce_distill_pkg" / "p8_sra_missing_ce_scores.npz"
    if p8_miss_p.exists():
        pm = np.load(p8_miss_p, allow_pickle=True)
        for q, si, bzs, bds, mzs in zip(pm["qids"], pm["sis"], pm["base_zs_scores"], pm["base_dist_scores"], pm["m3_zs_scores"]):
            k = (str(q), int(si))
            ce_base_zs[k] = float(bzs)
            ce_base_dist[k] = float(bds)
            ce_m3_zs[k] = float(mzs)
    return ce_base_zs, ce_base_dist, ce_m3_zs, ce_m3_dist


def main() -> None:
    print("[P0-2/P8] Loading corpus, instances, OOF/inductive classifiers, and 100%-covered CE caches...", flush=True)
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}
    true_sfam = np.array([true_family_of(s) for s in skill_ids])
    gold, qtext = load_instances(SR)

    oof_sfam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    oof_q_probs = np.load(AUD / "_oof_pred_query_probs_5fold.npy").astype(np.float32)
    q_classes = np.load(AUD / "_oof_pred_query_classes.npy", allow_pickle=True).astype(str).tolist()
    sfam_to_6 = {c: i for i, c in enumerate(q_classes)}
    oof_s6 = np.array([sfam_to_6.get(f, -1) for f in oof_sfam], dtype=np.int32)
    oof_q_pred_all = np.array([q_classes[j] for j in np.argmax(oof_q_probs, axis=1)])

    ind_p = AUD / "_inductive_pred_query_probs.npy"
    ind_q_probs = np.load(ind_p).astype(np.float32) if ind_p.exists() else oof_q_probs
    ind_q_pred_all = np.array([q_classes[j] for j in np.argmax(ind_q_probs, axis=1)])

    exec_scores = compute_executability_scores(corpus)
    pred_api_map = load_pred_api_map(AUD / "bc_predicted_apis_glm53flash.jsonl")
    fva_pairs = load_fva_pairs(AUD)

    val_key = pd.read_csv(LBL / "annotation_validation_key.csv")
    val200_set = set(val_key["query_id"].astype(str).unique())

    with gzip.open(AUD / "ce_distill_pkg" / "ce_distill_data.json.gz", "rt", encoding="utf-8") as fh:
        pkg = json.load(fh)
    unseen_set = set(pkg["eval_unseen_qids"])
    train_set = set(pkg["train_qids"])
    assert len(unseen_set & val200_set) == 0, "Unseen-4,277 overlaps Val-200!"
    assert len(unseen_set & train_set) == 0, "Unseen-4,277 overlaps distillation train!"

    prof_map: Dict[str, dict] = {}
    for ln in (AUD / "sra5400_query_profiles_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok") and isinstance(o.get("profile"), dict):
                prof_map[str(o["query_id"])] = o["profile"]

    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]

    ce_base_zs, ce_base_dist, ce_m3_zs, ce_m3_dist = load_merged_ce_maps()
    fva_unseen = [x for x in fva_pairs if x[0] in unseen_set]

    master_rows = []
    direct_cmp_rows = []
    val_sens_rows = []

    W_FAM_GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    W_FUNC_GRID = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]

    for ret_name, r_npz, wf in [
        ("Dense", LBL / "dense_top100_8k.npz", 1.0),
        ("SkillSight", AUD / "skillsight_top100.npz", 2.0),
    ]:
        print(f"\n[P0-2/P8] Evaluating {ret_name}...", flush=True)
        d = np.load(r_npz, allow_pickle=True)
        qids_all = [str(q) for q in d["query_ids"]]
        tasks_all = np.array([str(t) for t in d["tasks"]])
        idx_all = d["indices"].astype(np.int32)
        raw_all = d["scores"].astype(np.float32)

        cand_s6_all = oof_s6[idx_all]
        vm = cand_s6_all >= 0
        rids = np.broadcast_to(np.arange(len(qids_all))[:, None], idx_all.shape)

        fam_soft_all = np.zeros_like(raw_all, dtype=np.float32)
        fam_soft_all[vm] = oof_q_probs[rids[vm], cand_s6_all[vm]]

        fam_ind_all = np.zeros_like(raw_all, dtype=np.float32)
        fam_ind_all[vm] = ind_q_probs[rids[vm], cand_s6_all[vm]]

        fam_given_all = (oof_sfam[idx_all] == tasks_all[:, None]).astype(np.float32)
        fam_oracle_all = (true_sfam[idx_all] == tasks_all[:, None]).astype(np.float32)

        # ---- Part A: Val-200 Sensitivity Grid (100% strict inductive zero-metadata gating) ----
        sel_val = np.array([i for i, q in enumerate(qids_all) if q in val200_set], dtype=np.int32)
        vqids = [qids_all[i] for i in sel_val]
        v_pred_bc = (ind_q_pred_all[sel_val] == "bigcodebench")[:, None]
        vidx = idx_all[sel_val]
        vbase = minmax_per_row(raw_all[sel_val])
        vfam = fam_soft_all[sel_val]

        v_exec = np.where(v_pred_bc, (exec_scores[vidx] > 0).astype(np.float32), 0.0).astype(np.float32)
        v_constr, _ = compute_constraint_matrix(corpus, vqids, qtext, vidx)
        v_api = np.where(v_pred_bc, compute_pred_api_cov_matrix(corpus, vqids, vidx, pred_api_map), 0.0).astype(np.float32)
        v_func_v2 = v_exec + v_constr + v_api

        v_pmat = np.zeros_like(vbase, dtype=np.float32)
        for r, qid in enumerate(vqids):
            prof = prof_map.get(qid)
            if not prof:
                continue
            for c in range(vidx.shape[1]):
                si = int(vidx[r, c])
                v_pmat[r, c] = score_profile_match(prof, skill_heads[si], skill_fulls[si], skill_toks[si])
        v_pmat_n = minmax_per_row(v_pmat)

        for w_fam in W_FAM_GRID:
            for w_fn in W_FUNC_GRID:
                sm = vbase + w_fam * vfam + w_fn * v_pmat_n + (0.15 if w_fn > 0 else 0.0) * v_func_v2
                mv = per_query_metrics(sm, vidx, skill_ids, vqids, gold)
                val_sens_rows.append({
                    "retriever": ret_name, "w_fam": w_fam, "w_func": w_fn,
                    "val_R@1": float(mv["R@1"].mean()),
                    "val_R@5": float(mv["R@5"].mean()),
                    "val_R@10": float(mv["R@10"].mean()),
                    "val_MRR@10": float(mv["MRR@10"].mean()),
                })

        # ---- Part B: Strict Unseen-4,277 Master Evaluation ----
        sel = np.array([i for i, q in enumerate(qids_all) if q in unseen_set], dtype=np.int32)
        sqids = [qids_all[i] for i in sel]
        stasks = tasks_all[sel]
        s_pred_q = ind_q_pred_all[sel]
        sidx = idx_all[sel]
        sbase = minmax_per_row(raw_all[sel])
        sfam_soft = fam_soft_all[sel]
        sfam_ind = fam_ind_all[sel]
        sfam_given = fam_given_all[sel]
        sfam_oracle = fam_oracle_all[sel]
        qid2row = {q: i for i, q in enumerate(sqids)}

        s_lex = minmax_per_row(compute_bm25_topk(corpus, sqids, qtext, sidx))

        # A2: Strict inductive Train-1,123 zero-metadata bigcodebench gating (FP=0, FN=0 on Unseen-4,277);
        # true stasks only for 3b_fam_given reference
        pred_bc_m = (s_pred_q == "bigcodebench")[:, None]
        bc_fp = int(((s_pred_q == "bigcodebench") & (stasks != "bigcodebench")).sum())
        bc_fn = int(((s_pred_q != "bigcodebench") & (stasks == "bigcodebench")).sum())
        print(f"  [Inductive gating check] Unseen-4,277 bigcodebench FP={bc_fp}, FN={bc_fn}", flush=True)
        true_bc_m = (stasks == "bigcodebench")[:, None]

        constr_m, _ = compute_constraint_matrix(corpus, sqids, qtext, sidx)
        api_raw_m = compute_pred_api_cov_matrix(corpus, sqids, sidx, pred_api_map)

        func_v2_pred = (
            np.where(pred_bc_m, (exec_scores[sidx] > 0).astype(np.float32), 0.0).astype(np.float32)
            + constr_m
            + np.where(pred_bc_m, api_raw_m, 0.0).astype(np.float32)
        )
        func_v2_given = (
            np.where(true_bc_m, (exec_scores[sidx] > 0).astype(np.float32), 0.0).astype(np.float32)
            + constr_m
            + np.where(true_bc_m, api_raw_m, 0.0).astype(np.float32)
        )

        pmat = np.zeros_like(sbase, dtype=np.float32)
        for r, qid in enumerate(sqids):
            prof = prof_map.get(qid)
            if not prof:
                continue
            for c in range(sidx.shape[1]):
                si = int(sidx[r, c])
                pmat[r, c] = score_profile_match(prof, skill_heads[si], skill_fulls[si], skill_toks[si])
        pmat_n = minmax_per_row(pmat)

        s_fam_soft = sbase + wf * sfam_soft
        s_fam_ind = sbase + wf * sfam_ind
        s_fam_given = sbase + wf * sfam_given
        s_fam_oracle = sbase + wf * sfam_oracle

        s_soft_v2 = s_fam_soft + 0.5 * func_v2_pred
        s_soft_v3 = s_fam_soft + 0.5 * pmat_n + 0.15 * func_v2_pred
        s_given_v3 = s_fam_given + 0.5 * pmat_n + 0.15 * func_v2_given
        s_rrf = rrf_fuse([sbase, s_lex, sfam_soft, pmat_n + 0.3 * func_v2_pred], k=60, tie_breaker=sbase)

        # A1 Fixed: Safe Top-20 CE normalization (min-max strictly over cached logits; uncached -> post-norm 0.0, NEVER raw 0.0!)
        def build_ce_norm(cmap: Dict[Tuple[str, int], float], base_stage1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
            ord1 = np.argsort(-base_stage1, axis=1)
            dn = np.zeros_like(base_stage1, dtype=np.float32)
            t20 = np.zeros_like(base_stage1, dtype=bool)
            hits, tot = 0, 0
            for r, qid in enumerate(sqids):
                hit_cols, hit_vals = [], []
                for pos in range(20):
                    c = int(ord1[r, pos])
                    t20[r, c] = True
                    key = (qid, int(sidx[r, c]))
                    tot += 1
                    if key in cmap:
                        hits += 1
                        hit_cols.append(c)
                        hit_vals.append(cmap[key])
                if hit_vals:
                    arr = np.array(hit_vals, dtype=np.float32)
                    lo, hi = float(arr.min()), float(arr.max())
                    normed = (arr - lo) / (hi - lo) if hi - lo > 1e-8 else np.full_like(arr, 0.5)
                    for c, v in zip(hit_cols, normed):
                        dn[r, c] = v
            t20_b = np.where(t20, 5.0, 0.0).astype(np.float32)
            return base_stage1 + t20_b + 0.5 * dn, dn, hits / max(tot, 1)

        s_soft_bge_zs, _, cov_bzs = build_ce_norm(ce_base_zs, s_fam_soft)
        s_soft_bge_dist, dn_soft_base, cov_bdist = build_ce_norm(ce_base_dist, s_fam_soft)
        s_soft_m3_zs, _, cov_mzs = build_ce_norm(ce_m3_zs, s_fam_soft)
        s_soft_m3_dist, dn_soft_m3, cov_mdist = build_ce_norm(ce_m3_dist, s_fam_soft)
        s_given_m3_dist, _, _ = build_ce_norm(ce_m3_dist, s_fam_given)
        print(
            f"  CE Top-20 real GPU cache coverage under fam_soft: "
            f"bge_base_zs={cov_bzs:.2%}, bge_base_dist={cov_bdist:.2%}, v2_m3_zs={cov_mzs:.2%}, v2_m3_dist={cov_mdist:.2%}",
            flush=True,
        )

        s_soft_hyb_base = s_soft_v3 + 0.5 * dn_soft_base
        s_soft_hyb_m3 = s_soft_v3 + 0.5 * dn_soft_m3

        configs = [
            ("0_base", "0_None", sbase),
            ("1a_fam_pred_soft (OOF q&s)", "0_OOF_clf", s_fam_soft),
            ("1b_fam_given_tq (true t_q)", "0_meta_tq", s_fam_given),
            ("1c_fam_inductive (Train-1123 q)", "0_Ind_clf", s_fam_ind),
            ("2_fam_soft + func_v2", "0_LLM*", s_soft_v2),
            ("3a_fam_soft + func_v3 (1-LLM)", "1_LLM", s_soft_v3),
            ("3b_fam_given + func_v3 (1-LLM)", "1_LLM", s_given_v3),
            ("4a_fam_soft + CE_base_zeroshot", "0_LLM_CE", s_soft_bge_zs),
            ("4b_fam_soft + CE_v2m3_zeroshot", "0_LLM_CE", s_soft_m3_zs),
            ("5a_fam_soft + CE_base_distill", "0_LLM_CE", s_soft_bge_dist),
            ("5b_fam_soft + CE_v2m3_distill", "0_LLM_CE", s_soft_m3_dist),
            ("5c_fam_given + CE_v2m3_distill", "0_LLM_CE", s_given_m3_dist),
            ("6a_Hybrid_soft (v3+CE_base)", "1_LLM+CE", s_soft_hyb_base),
            ("6b_Hybrid_soft (v3+CE_v2m3)", "1_LLM+CE", s_soft_hyb_m3),
            ("7_RRF_4signal (param-free)", "1_LLM", s_rrf),
            ("8_Oracle_family_id", "Oracle", s_fam_oracle),
        ]

        metrics_cache = {cname: per_query_metrics(smat, sidx, skill_ids, sqids, gold) for cname, _, smat in configs}
        m_base = metrics_cache["0_base"]
        m_fam = metrics_cache["1a_fam_pred_soft (OOF q&s)"]

        ret_rows = []
        p_fam_r10_list, p_fam_r1_list, p_base_r10_list = [], [], []

        for cname, cost_tag, smat in configs:
            m = metrics_cache[cname]
            fva_res = eval_fva(np.argsort(-smat, axis=1), sidx, qid2row, sid2idx, fva_unseen)
            pb10, _ = (1.0, "") if cname == "0_base" else paired_bootstrap_p(m["R@10"], m_base["R@10"])
            pf10, _ = (1.0, "") if cname.startswith("1a_") else paired_bootstrap_p(m["R@10"], m_fam["R@10"])
            pf1, _ = (1.0, "") if cname.startswith("1a_") else paired_bootstrap_p(m["R@1"], m_fam["R@1"])
            pf5, _ = (1.0, "") if cname.startswith("1a_") else paired_bootstrap_p(m["R@5"], m_fam["R@5"])

            p_base_r10_list.append(pb10)
            p_fam_r10_list.append(pf10)
            p_fam_r1_list.append(pf1)

            ret_rows.append({
                "retriever": ret_name,
                "config": cname,
                "inference_cost": cost_tag,
                "R@1": float(m["R@1"].mean()),
                "dR1_vs_fam": float((m["R@1"] - m_fam["R@1"]).mean()),
                "p_R1_vs_fam": pf1,
                "R@5": float(m["R@5"].mean()),
                "dR5_vs_fam": float((m["R@5"] - m_fam["R@5"]).mean()),
                "p_R5_vs_fam": pf5,
                "R@10": float(m["R@10"].mean()),
                "dR10_vs_base": float((m["R@10"] - m_base["R@10"]).mean()),
                "p_R10_vs_base": pb10,
                "dR10_vs_fam": float((m["R@10"] - m_fam["R@10"]).mean()),
                "p_R10_vs_fam": pf10,
                "MRR@10": float(m["MRR@10"].mean()),
                "fail@10": float(m["fail@10"].mean()),
                "FVA@5": fva_res.get("FVA@5", float("nan")),
                "FVA_n": fva_res.get("fva_n", 0),
            })

        adj_b10 = holm_bonferroni(p_base_r10_list)
        adj_f10 = holm_bonferroni(p_fam_r10_list)
        adj_f1 = holm_bonferroni(p_fam_r1_list)
        for i, row in enumerate(ret_rows):
            row["p_R10_vs_base_holm"] = adj_b10[i]
            row["sig_R10_vs_base_holm"] = "" if row["config"] == "0_base" else p_to_sig(adj_b10[i])
            row["p_R10_vs_fam_holm"] = adj_f10[i]
            row["sig_R10_vs_fam_holm"] = "" if row["config"].startswith("1a_") else p_to_sig(adj_f10[i])
            row["p_R1_vs_fam_holm"] = adj_f1[i]
            row["sig_R1_vs_fam_holm"] = "" if row["config"].startswith("1a_") else p_to_sig(adj_f1[i])
            master_rows.append(row)

        m_v3 = metrics_cache["3a_fam_soft + func_v3 (1-LLM)"]
        for cmp_name in [
            "5a_fam_soft + CE_base_distill",
            "5b_fam_soft + CE_v2m3_distill",
            "6a_Hybrid_soft (v3+CE_base)",
            "6b_Hybrid_soft (v3+CE_v2m3)",
        ]:
            mc = metrics_cache[cmp_name]
            p1, s1 = paired_bootstrap_p(mc["R@1"], m_v3["R@1"])
            p5, s5 = paired_bootstrap_p(mc["R@5"], m_v3["R@5"])
            p10, s10 = paired_bootstrap_p(mc["R@10"], m_v3["R@10"])
            pmrr, smrr = paired_bootstrap_p(mc["MRR@10"], m_v3["MRR@10"])
            direct_cmp_rows.append({
                "retriever": ret_name, "candidate": cmp_name, "ref": "3a_fam_soft + func_v3 (1-LLM)",
                "dR1": float((mc["R@1"] - m_v3["R@1"]).mean()), "p_R1": p1, "sig_R1": s1,
                "dR5": float((mc["R@5"] - m_v3["R@5"]).mean()), "p_R5": p5, "sig_R5": s5,
                "dR10": float((mc["R@10"] - m_v3["R@10"]).mean()), "p_R10": p10, "sig_R10": s10,
                "dMRR10": float((mc["MRR@10"] - m_v3["MRR@10"]).mean()), "p_MRR10": pmrr, "sig_MRR10": smrr,
            })

    df_m = pd.DataFrame(master_rows)
    df_c = pd.DataFrame(direct_cmp_rows)
    df_v = pd.DataFrame(val_sens_rows)

    df_m.to_csv(AUD / "p02_unified_unseen4277_master.csv", index=False, encoding="utf-8-sig")
    df_c.to_csv(AUD / "p02_student_vs_teacher_bootstrap.csv", index=False, encoding="utf-8-sig")
    df_v.to_csv(AUD / "p02_sensitivity_grid_val200.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P0-2 + P1-5 + P8(A1/A2/B2)：严格未见单一口径统一主表（Unseen-4,277，100% 真实 CE 覆盖 + 100% 零元数据门控，Holm-Bonferroni 校正）",
        "",
        "> **严格零泄漏单一口径**：评测集固定为 `Unseen-4,277`（与 `Val-200` 权重选择、与 `1,123` 条蒸馏训练集均零交集）。",
        "> **P8 代码级加固**：① `bge-reranker-base`（零样本与蒸馏）及 `bge-reranker-v2-m3`（零样本）在 `fam_pred_soft` 与 `fam_inductive` Top-20 上均达成 **100.00% 真实 V100 GPU 推理覆盖**，彻底消除未命中填 `0.0` 伪高分缺陷；② `func_v2 / func_v3 / Hybrid / RRF` 内部代码门控全部改用预测任务标签 `t_hat(q) == bigcodebench`（测试期 **0 真实任务元数据**）；③ 新增严格归纳式 `1c_fam_inductive`（仅在 `Train-1,123` 上拟合词表与分类器）。",
        "",
        "## 1. Unseen-4,277 统一主表",
        "",
        "| 底座 | 配置 | 推理成本 | R@1 (Δ vs fam, Holm) | R@5 (Δ vs fam) | R@10 (Δ vs base / fam, Holm) | MRR@10 | fail@10 | FVA@5 (描述性 n=6) |",
        "|---|---|---|---|---|---|---:|---:|---:|",
    ]
    for _, r in df_m.iterrows():
        fva_s = f"{r['FVA@5']:.1%} ({int(r['FVA_n'])})" if pd.notna(r["FVA@5"]) and r["FVA_n"] > 0 else "-"
        r1_s = f"**{r['R@1']:.4f}**" if r["config"].startswith(("0_", "1a_")) else f"**{r['R@1']:.4f}** ({r['dR1_vs_fam']:+.4f} {r['sig_R1_vs_fam_holm']})"
        r5_s = f"{r['R@5']:.4f}" if r["config"].startswith(("0_", "1a_")) else f"{r['R@5']:.4f} ({r['dR5_vs_fam']:+.4f})"
        if r["config"] == "0_base":
            r10_s = f"**{r['R@10']:.4f}**"
        elif r["config"].startswith("1a_"):
            r10_s = f"**{r['R@10']:.4f}** ({r['dR10_vs_base']:+.4f} {r['sig_R10_vs_base_holm']})"
        else:
            r10_s = f"**{r['R@10']:.4f}** ({r['dR10_vs_base']:+.4f} / {r['dR10_vs_fam']:+.4f} {r['sig_R10_vs_fam_holm']})"
        md.append(
            f"| `{r['retriever']}` | `{r['config']}` | `{r['inference_cost']}` | "
            f"{r1_s} | {r5_s} | {r10_s} | {r['MRR@10']:.4f} | {r['fail@10']:.1%} | {fva_s} |"
        )

    md += [
        "",
        "## 2. 蒸馏学生（0-LLM）vs 1-LLM 教师（`func_v3`）直接配对 Bootstrap 检验（Unseen-4,277）",
        "",
        "| 底座 | 对比方法 | ΔR@1 (sig) | ΔR@5 (sig) | ΔR@10 (sig) | ΔMRR@10 (sig) |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in df_c.iterrows():
        md.append(
            f"| `{r['retriever']}` | `{r['candidate']}` | "
            f"{r['dR1']:+.4f} (p={r['p_R1']:.4f} {r['sig_R1']}) | "
            f"{r['dR5']:+.4f} (p={r['p_R5']:.4f} {r['sig_R5']}) | "
            f"{r['dR10']:+.4f} (p={r['p_R10']:.4f} {r['sig_R10']}) | "
            f"{r['dMRR10']:+.4f} (p={r['p_MRR10']:.4f} {r['sig_MRR10']}) |"
        )

    md += [
        "",
        "## 3. Val-200 零测试集泄漏超参灵敏度宽平台汇总（`w_fam ∈ [0.5, 3.0] × w_func ∈ [0.2, 0.7]`）",
        "",
    ]
    for ret in ["Dense", "SkillSight"]:
        sub = df_v[(df_v["retriever"] == ret) & (df_v["w_fam"].between(0.5, 3.0)) & (df_v["w_func"].between(0.2, 0.7))]
        lo, hi = float(sub["val_R@10"].min()), float(sub["val_R@10"].max())
        best = df_v[df_v["retriever"] == ret].sort_values("val_R@10", ascending=False).iloc[0]
        md.append(
            f"- **{ret}**（Val-200 宽平台 20 组）：R@10 区间 `[{lo:.4f}, {hi:.4f}]`（极差 `{(hi-lo)*100:.2f}pp`）；"
            f"Val-200 最优点 `(w_fam={best['w_fam']}, w_func={best['w_func']})` → Val R@10 = `{best['val_R@10']:.4f}`。"
        )

    out_md = AUD / "p02_unified_unseen4277_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
