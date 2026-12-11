#!/usr/bin/env python
"""Paired bootstrap significance tests (10,000 resamples, two-sided) for all core
experimental comparisons in the thesis:
  1. SRA-Bench Dense & SkillSight unified rerank.py (Full 5,400 & Holdout 5,200)
  2. BigCodeBench 1,140 inference-time LLM function-level API reranking
  3. Validation 200 cross-task LLM functional slot matching
  4. ToolRet external validity (Clean vs Web-Polluted, Stage 1 & Stage 2)
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

# Reuse exact signal builders from rerank.py
from rerank import (
    TASKS,
    compute_bm25_topk,
    compute_constraint_matrix,
    compute_executability_scores,
    compute_pred_api_cov_matrix,
    load_corpus,
    load_instances,
    load_pred_api_map,
    minmax_per_row,
    rrf_fuse,
)

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL = BASE / "标注"
EXT = BASE / "outputs" / "external_toolret"
SR = Path(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight\复现实验\SkillSight复现\third_party\SR-Agents-main"
)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    """Test whether mean(a) differs from mean(b) using paired bootstrap."""
    diff = (a - b).astype(np.float64)
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    # Two-sided p-value
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
    return {
        "n": int(n),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta": obs,
        "ci_lo": lo,
        "ci_hi": hi,
        "p_value": p_val,
        "sig": sig,
    }


def per_query_metrics(
    sc_mat: np.ndarray,
    idx: np.ndarray,
    skill_ids: List[str],
    qids: List[str],
    gold: Dict[str, Set[str]],
) -> Dict[str, np.ndarray]:
    order = np.argsort(-sc_mat, axis=1)[:, :10]
    n = len(qids)
    r1 = np.zeros(n, dtype=np.float64)
    r5 = np.zeros(n, dtype=np.float64)
    r10 = np.zeros(n, dtype=np.float64)
    mrr = np.zeros(n, dtype=np.float64)
    for r in range(n):
        gs = gold.get(qids[r], set())
        if not gs:
            continue
        top = idx[r][order[r]]
        ng = len(gs)
        r1[r] = len(gs & {skill_ids[top[0]]}) / ng
        r5[r] = len(gs & {skill_ids[j] for j in top[:5]}) / ng
        r10[r] = len(gs & {skill_ids[j] for j in top[:10]}) / ng
        for rk, j in enumerate(top, 1):
            if skill_ids[j] in gs:
                mrr[r] = 1.0 / rk
                break
    return {"R@1": r1, "R@5": r5, "R@10": r10, "MRR@10": mrr}


def main() -> None:
    print("[1/3] Loading SRA-Bench data & precomputed OOF / API caches...")
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    gold, qtext = load_instances(SR)
    pred_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    exec_scores = compute_executability_scores(corpus)
    pred_api_map = load_pred_api_map(AUD / "bc_predicted_apis_glm53flash.jsonl")

    ps = pd.read_csv(LBL / "pilot_sample.csv")
    ps["query_id"] = ps["query_id"].astype(str)
    val_qids = set(ps[ps["split"] == "validation"]["query_id"])

    results = []

    def record(group: str, comparison: str, metric: str, a: np.ndarray, b: np.ndarray):
        res = paired_bootstrap(a, b)
        results.append({"group": group, "comparison": comparison, "metric": metric, **res})
        print(
            f"  [{group}] {comparison:38s} | {metric:6s}: "
            f"{res['mean_b']:.4f} -> {res['mean_a']:.4f} ({res['delta']:+.4f}, "
            f"95%CI [{res['ci_lo']:+.4f},{res['ci_hi']:+.4f}], p={res['p_value']:.4g} {res['sig']})"
        )

    print("[2/3] Testing SRA-Bench Dense, SkillSight, BigCodeBench, and Validation Route B...")
    for ret_name, npz_path, opt_w in [
        ("Dense", LBL / "dense_top100_8k.npz", (1.0, 0.05, 2.0, 0.5)),
        ("SkillSight", AUD / "skillsight_top100.npz", (1.0, 0.5, 1.0, 0.5)),
    ]:
        d = np.load(npz_path, allow_pickle=True)
        qids = [str(q) for q in d["query_ids"]]
        tasks = np.array([str(t) for t in d["tasks"]])
        idx = d["indices"].astype(np.int32)
        raw = d["scores"].astype(np.float32)
        s_base = minmax_per_row(raw)
        s_lex = minmax_per_row(compute_bm25_topk(corpus, qids, qtext, idx))
        fam = (pred_fam[idx] == tasks[:, None]).astype(np.float32)
        bc_mask = (tasks == "bigcodebench")[:, None]
        exec_ind = np.where(bc_mask, (exec_scores[idx] > 0).astype(np.float32), 0.0).astype(np.float32)
        constr_mat, _ = compute_constraint_matrix(corpus, qids, qtext, idx)
        pred_api_mat = compute_pred_api_cov_matrix(corpus, qids, idx, pred_api_map)
        func_v2 = exec_ind + constr_mat + pred_api_mat

        w1, w2, w3, w4 = opt_w
        m_base = per_query_metrics(raw, idx, skill_ids, qids, gold)
        m_fam = per_query_metrics(s_base + 1.0 * fam, idx, skill_ids, qids, gold)
        m_fam_api = per_query_metrics(s_base + 1.0 * fam + 0.5 * pred_api_mat, idx, skill_ids, qids, gold)
        m_fam_func = per_query_metrics(s_base + w3 * fam + w4 * func_v2, idx, skill_ids, qids, gold)
        m_full = per_query_metrics(w1 * s_base + w2 * s_lex + w3 * fam + w4 * func_v2, idx, skill_ids, qids, gold)
        m_rrf = per_query_metrics(rrf_fuse([s_base, s_lex, fam, func_v2], k=60, tie_breaker=s_base), idx, skill_ids, qids, gold)

        ho = np.array([q not in val_qids for q in qids], dtype=bool)
        bc = tasks == "bigcodebench"

        # Full 5,400 & Holdout 5,200 core tests
        record(f"SRA-{ret_name}(5400)", "family_oof vs base", "R@10", m_fam["R@10"], m_base["R@10"])
        best_m = m_full if ret_name == "Dense" else m_fam_func
        best_lbl = "linear_full" if ret_name == "Dense" else "family_oof+func_v2"
        record(f"SRA-{ret_name}(5400)", f"{best_lbl} vs family_oof", "R@1", best_m["R@1"], m_fam["R@1"])
        record(f"SRA-{ret_name}(5400)", f"{best_lbl} vs family_oof", "R@5", best_m["R@5"], m_fam["R@5"])
        record(f"SRA-{ret_name}(5400)", f"{best_lbl} vs family_oof", "R@10", best_m["R@10"], m_fam["R@10"])
        record(f"SRA-{ret_name}(5400)", f"{best_lbl} vs rrf_4signal", "R@10", best_m["R@10"], m_rrf["R@10"])
        record(f"SRA-{ret_name}(HO5200)", f"{best_lbl} vs base", "R@10", best_m["R@10"][ho], m_base["R@10"][ho])
        record(f"SRA-{ret_name}(HO5200)", f"{best_lbl} vs family_oof", "R@1", best_m["R@1"][ho], m_fam["R@1"][ho])
        record(f"SRA-{ret_name}(HO5200)", f"{best_lbl} vs family_oof", "R@10", best_m["R@10"][ho], m_fam["R@10"][ho])

        # BigCodeBench 1,140 Route A tests
        record(f"BigCode-{ret_name}(1140)", "fam+pred_api(0.5) vs family_oof", "R@1", m_fam_api["R@1"][bc], m_fam["R@1"][bc])
        record(f"BigCode-{ret_name}(1140)", "fam+pred_api(0.5) vs family_oof", "R@5", m_fam_api["R@5"][bc], m_fam["R@5"][bc])
        record(f"BigCode-{ret_name}(1140)", "fam+pred_api(0.5) vs family_oof", "R@10", m_fam_api["R@10"][bc], m_fam["R@10"][bc])

        # Route B Validation 200 tests (Dense)
        if ret_name == "Dense":
            slot_jsonl = AUD / "val_slot_scores_glm53flash.jsonl"
            smap = {}
            for ln in slot_jsonl.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    o = json.loads(ln)
                    if o.get("ok"):
                        smap[(str(o["query_id"]), str(o["skill_id"]))] = (int(o["action"]), int(o["input_source"]), int(o["output_contract"]))
            val_rows = np.where(~ho)[0]
            fam_sc_v = (s_base + 1.0 * fam)[val_rows]
            ord_f = np.argsort(-fam_sc_v, axis=1)
            slot_w = np.zeros_like(fam_sc_v, dtype=np.float32)
            topm = np.zeros_like(fam_sc_v, dtype=bool)
            for pos_r, r in enumerate(val_rows):
                qid = qids[r]
                for p in range(15):
                    c = int(ord_f[pos_r, p])
                    topm[pos_r, c] = True
                    sc = smap.get((qid, skill_ids[int(idx[r, c])]))
                    if sc:
                        a, inp, out = sc
                        slot_w[pos_r, c] = (0.5 * a + 0.3 * inp + 0.2 * out) / 2.0
            sc_slot = fam_sc_v + np.where(topm, 1.0, 0.0).astype(np.float32) + 0.5 * slot_w
            v_qids = [qids[r] for r in val_rows]
            v_tasks = tasks[val_rows]
            m_vfam = per_query_metrics(fam_sc_v, idx[val_rows], skill_ids, v_qids, gold)
            m_vslot = per_query_metrics(sc_slot, idx[val_rows], skill_ids, v_qids, gold)

            record("Val-RouteB(200)", "fam+slot_w(0.5) vs family_oof", "R@1", m_vslot["R@1"], m_vfam["R@1"])
            record("Val-RouteB(200)", "fam+slot_w(0.5) vs family_oof", "R@5", m_vslot["R@5"], m_vfam["R@5"])
            record("Val-RouteB(200)", "fam+slot_w(0.5) vs family_oof", "R@10", m_vslot["R@10"], m_vfam["R@10"])
            record("Val-RouteB(200)", "fam+slot_w(0.5) vs family_oof", "MRR@10", m_vslot["MRR@10"], m_vfam["MRR@10"])
            nc = v_tasks != "bigcodebench"
            record("Val-RouteB(NonCode158)", "fam+slot_w(0.5) vs family_oof", "R@1", m_vslot["R@1"][nc], m_vfam["R@1"][nc])
            tq = v_tasks == "toolqa"
            record("Val-RouteB(toolqa53)", "fam+slot_w(0.5) vs family_oof", "R@1", m_vslot["R@1"][tq], m_vfam["R@1"][tq])
            th = v_tasks == "theoremqa"
            record("Val-RouteB(theoremqa28)", "fam+slot_w(0.5) vs family_oof", "R@5", m_vslot["R@5"][th], m_vfam["R@5"][th])

    print("[3/3] Testing ToolRet external validity Stage 1 & Stage 2...")
    import sys
    sys.path.insert(0, str(EXT))
    from external_toolret_eval import QUERY_FILES, load_queries, retrieve_top100_tfidf

    tqids, ttasks, tqtexts, tgold = load_queries()
    tc = pd.read_parquet(EXT / "tools_code.parquet")
    tw = pd.read_parquet(EXT / "tools_web.parquet")
    code_ids = tc["id"].astype(str).tolist()
    code_docs = tc["documentation"].astype(str).tolist()
    web_ids = tw["id"].astype(str).tolist()
    web_docs = tw["documentation"].astype(str).tolist()

    rng = np.random.default_rng(0)
    pilot_rows = []
    for fam in sorted(QUERY_FILES):
        r_fam = np.where(ttasks == fam)[0]
        pilot_rows.extend(sorted(rng.choice(r_fam, size=min(20, len(r_fam)), replace=False).tolist()))
    pilot_rows = np.array(pilot_rows, dtype=np.int32)

    smap_t = {}
    for ln in (EXT / "toolret_slot_scores_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok"):
                smap_t[(str(o["qid"]), str(o["tid"]))] = (int(o["a"]), int(o["i"]), int(o["o"]))

    for rname, tids, tdocs in [
        ("RegimeA_CleanCode", code_ids, code_docs),
        ("RegimeB_WebPolluted", code_ids + web_ids, code_docs + web_docs),
    ]:
        tidx, traw = retrieve_top100_tfidf(tdocs, tqtexts, top_k=100)
        tnorm = minmax_per_row(traw)
        tpred = np.load(EXT / f"_oof_fam_{rname}.npy", allow_pickle=True).astype(str)
        tfam = (tpred[tidx] == ttasks[:, None]).astype(np.float32)
        s_fam = tnorm + 1.0 * tfam
        mt_base = per_query_metrics(traw, tidx, tids, tqids, tgold)
        mt_fam = per_query_metrics(s_fam, tidx, tids, tqids, tgold)
        record(f"ToolRet-{rname}(1252)", "family_oof vs base", "R@10", mt_fam["R@10"], mt_base["R@10"])

        # Pilot 120 Stage 2 slot
        ord_f = np.argsort(-s_fam, axis=1)
        slot_m = np.zeros_like(tnorm, dtype=np.float32)
        top10 = np.zeros_like(tnorm, dtype=bool)
        for r in pilot_rows:
            qid = tqids[r]
            for pos in range(10):
                c = int(ord_f[r, pos])
                top10[r, c] = True
                sc = smap_t.get((qid, tids[int(tidx[r, c])]))
                if sc:
                    a, i_s, o_s = sc
                    slot_m[r, c] = (0.5 * a + 0.3 * i_s + 0.2 * o_s) / 2.0
        s_slot = s_fam + np.where(top10, 1.0, 0.0).astype(np.float32) + 1.0 * slot_m
        mt_slot = per_query_metrics(s_slot[pilot_rows], tidx[pilot_rows], tids, [tqids[r] for r in pilot_rows], tgold)
        mt_fam_p = per_query_metrics(s_fam[pilot_rows], tidx[pilot_rows], tids, [tqids[r] for r in pilot_rows], tgold)
        record(f"ToolRet-{rname}(120)", "fam+slot(1.0) vs family_oof", "R@1", mt_slot["R@1"], mt_fam_p["R@1"])
        record(f"ToolRet-{rname}(120)", "fam+slot(1.0) vs family_oof", "R@5", mt_slot["R@5"], mt_fam_p["R@5"])
        record(f"ToolRet-{rname}(120)", "fam+slot(1.0) vs family_oof", "MRR@10", mt_slot["MRR@10"], mt_fam_p["MRR@10"])

    out_df = pd.DataFrame(results)
    out_csv = AUD / "significance_tests.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    md = [
        "# 配对 Bootstrap 统计显著性检验汇总（10,000 次重采样，双侧检验）",
        "",
        "标记说明：`***` $p < 0.001$，`**` $p < 0.01$，`*` $p < 0.05$，`ns` 不显著。",
        "",
        "| 实验组 | 对比 | 指标 | n | 基线均值 | 新方法均值 | Δ [95% CI] | p-value | 显著性 |",
        "|---|---|---|---:|---:|---:|---|---:|---|",
    ]
    for _, r in out_df.iterrows():
        md.append(
            f"| `{r['group']}` | `{r['comparison']}` | {r['metric']} | {int(r['n'])} | "
            f"{r['mean_b']:.4f} | **{r['mean_a']:.4f}** | {r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | "
            f"{r['p_value']:.4g} | **{r['sig']}** |"
        )
    out_md = AUD / "significance_tests.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved: {out_csv}\nSaved: {out_md}")


if __name__ == "__main__":
    main()
