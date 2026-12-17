#!/usr/bin/env python
"""P0-5 + P8(A1/A2/C2): Controlled Comparison of Query-Expansion Baselines (HyDE & Query2doc)
vs Our O(1) Structured Functional Profile (`func_v3`) & Zero-LLM Distilled CE
on Stratified Strictly Unseen Holdout-600 (100/task x 6 tasks, 100% inside Unseen-4,277).

P8 Upgrades:
  - A1 Fixed: Merges `p8_sra_missing_ce_scores.npz` (100% real CE coverage for `bge-base` + safe post-norm 0.0).
  - A2 Fixed: Gates `func_v2` strictly by predicted query task `oof_q_pred == "bigcodebench"`.
  - C2 Added: Evaluates BOTH (a) Controlled Same-Top-100 Candidate Rescoring AND
    (b) Full-Corpus 26,262 First-Stage Dense Retrieval (`hyde_top100_idx` / `q2d_top100_idx`) + `fam_pred_soft`!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p02_unified_unseen4277_master import load_merged_ce_maps
from paths_cfg import AUD, BASE, LBL, SR
from rerank import (
    compute_bm25_topk,
    compute_constraint_matrix,
    compute_executability_scores,
    compute_pred_api_cov_matrix,
    load_corpus,
    load_instances,
    load_pred_api_map,
    minmax_per_row,
)
from val_query_profile_o1 import TOKEN_RE, paired_bootstrap_p, per_query_metrics, score_profile_match


def main() -> None:
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    gold, qtext = load_instances(SR)

    oof_sfam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    oof_q_probs = np.load(AUD / "_oof_pred_query_probs_5fold.npy").astype(np.float32)
    q_classes = np.load(AUD / "_oof_pred_query_classes.npy", allow_pickle=True).astype(str).tolist()
    sfam_to_6 = {c: i for i, c in enumerate(q_classes)}
    oof_s6 = np.array([sfam_to_6.get(f, -1) for f in oof_sfam], dtype=np.int32)
    ind_p = AUD / "_inductive_pred_query_probs.npy"
    ind_q_probs = np.load(ind_p).astype(np.float32) if ind_p.exists() else oof_q_probs
    ind_q_pred_all = np.array([q_classes[j] for j in np.argmax(ind_q_probs, axis=1)])

    exec_scores = compute_executability_scores(corpus)
    pred_api_map = load_pred_api_map(AUD / "bc_predicted_apis_glm53flash.jsonl")

    prof_map: Dict[str, dict] = {}
    for ln in (AUD / "holdout600_query_profiles_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok") and isinstance(o.get("profile"), dict):
                prof_map[str(o["query_id"])] = o["profile"]

    hyde_map: Dict[str, str] = {}
    hyde_lats, hyde_ptoks, hyde_ctoks = [], [], []
    for ln in (AUD / "p05_holdout600_hyde_docs_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok") and o.get("hyde_doc"):
                hyde_map[str(o["query_id"])] = str(o["hyde_doc"])
                hyde_lats.append(float(o.get("latency_ms", 0)))
                hyde_ptoks.append(int(o.get("prompt_tokens", 0)))
                hyde_ctoks.append(int(o.get("completion_tokens", 0)))

    h_npz = np.load(AUD / "p05_hyde_q2d_qwen3_scores.npz", allow_pickle=True)
    h_qids = [str(q) for q in h_npz["qids"]]
    hyde_enc_ms = float(h_npz["hyde_encode_ms_per_q"][0])
    q2d_enc_ms = float(h_npz["q2d_encode_ms_per_q"][0])

    _, ce_base_map, _, ce_m3_map = load_merged_ce_maps()

    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]

    q2d_text_map = {q: (qtext[q] + "\n" + hyde_map.get(q, "")) for q in h_qids}
    hyde_only_text_map = {q: hyde_map.get(q, "") for q in h_qids}

    rows = []
    cmp_rows = []

    for ret_name, r_npz, wf, hyde_key, q2d_key in [
        ("Dense", LBL / "dense_top100_8k.npz", 1.0, "hyde_on_dense100", "q2d_on_dense100"),
        ("SkillSight", AUD / "skillsight_top100.npz", 2.0, "hyde_on_ss100", "q2d_on_ss100"),
    ]:
        d = np.load(r_npz, allow_pickle=True)
        qids_all = [str(q) for q in d["query_ids"]]
        idx_all = d["indices"].astype(np.int32)
        raw_all = d["scores"].astype(np.float32)
        qid2r = {q: i for i, q in enumerate(qids_all)}

        sel = np.array([qid2r[q] for q in h_qids], dtype=np.int32)
        pred_bc_m = (ind_q_pred_all[sel] == "bigcodebench")[:, None]
        sidx = idx_all[sel]
        sbase = minmax_per_row(raw_all[sel])

        cand_s6 = oof_s6[sidx]
        sfam_soft = np.zeros_like(sbase, dtype=np.float32)
        vm = cand_s6 >= 0
        rids = np.broadcast_to(sel[:, None], sidx.shape)
        sfam_soft[vm] = oof_q_probs[rids[vm], cand_s6[vm]]
        s_fam = sbase + wf * sfam_soft

        s_hyde_dense = s_fam + 0.5 * minmax_per_row(h_npz[hyde_key].astype(np.float32))
        s_q2d_dense = s_fam + 0.5 * minmax_per_row(h_npz[q2d_key].astype(np.float32))
        s_q2d_bm25 = s_fam + 0.5 * minmax_per_row(compute_bm25_topk(corpus, h_qids, q2d_text_map, sidx))
        s_hyde_bm25 = s_fam + 0.5 * minmax_per_row(compute_bm25_topk(corpus, h_qids, hyde_only_text_map, sidx))

        pmat = np.zeros_like(sbase, dtype=np.float32)
        for r, qid in enumerate(h_qids):
            prof = prof_map.get(qid)
            if not prof:
                continue
            for c in range(sidx.shape[1]):
                si = int(sidx[r, c])
                pmat[r, c] = score_profile_match(prof, skill_heads[si], skill_fulls[si], skill_toks[si])
        pmat_n = minmax_per_row(pmat)
        s_ours_prof = s_fam + 0.5 * pmat_n

        exec_ind = np.where(pred_bc_m, (exec_scores[sidx] > 0).astype(np.float32), 0.0).astype(np.float32)
        constr_m, _ = compute_constraint_matrix(corpus, h_qids, qtext, sidx)
        pred_api_m = np.where(pred_bc_m, compute_pred_api_cov_matrix(corpus, h_qids, sidx, pred_api_map), 0.0).astype(np.float32)
        func_v2 = exec_ind + constr_m + pred_api_m
        s_ours_v3 = s_fam + 0.5 * pmat_n + 0.15 * func_v2

        ord_f = np.argsort(-s_fam, axis=1)

        def build_ce(cmap):
            dn = np.zeros_like(s_fam, dtype=np.float32)
            t20 = np.zeros_like(s_fam, dtype=bool)
            for r, qid in enumerate(h_qids):
                hit_cols, hit_vals = [], []
                for pos in range(20):
                    c = int(ord_f[r, pos])
                    t20[r, c] = True
                    key = (qid, int(sidx[r, c]))
                    if key in cmap:
                        hit_cols.append(c)
                        hit_vals.append(cmap[key])
                if hit_vals:
                    arr = np.array(hit_vals, dtype=np.float32)
                    lo, hi = float(arr.min()), float(arr.max())
                    normed = (arr - lo) / (hi - lo) if hi - lo > 1e-8 else np.full_like(arr, 0.5)
                    for c, v in zip(hit_cols, normed):
                        dn[r, c] = v
            return s_fam + np.where(t20, 5.0, 0.0).astype(np.float32) + 0.5 * dn, dn

        s_ce_base, dn_base = build_ce(ce_base_map)
        s_ce_m3, _ = build_ce(ce_m3_map)
        s_hyb = s_ours_v3 + 0.5 * dn_base

        cfgs = [
            ("0_base", "0 LLM", "No", sbase, sidx),
            ("1_fam_pred_soft", "0 LLM", "No", s_fam, sidx),
            ("2a_HyDE_Dense (Top-100 rerank)", "1 LLM", "Yes (GPU)", s_hyde_dense, sidx),
            ("2b_Query2doc_Dense (Top-100 rerank)", "1 LLM", "Yes (GPU)", s_q2d_dense, sidx),
            ("2c_HyDE_BM25 (unstructured lex)", "1 LLM", "No (CPU)", s_hyde_bm25, sidx),
            ("2d_Query2doc_BM25 (q+doc lex)", "1 LLM", "No (CPU)", s_q2d_bm25, sidx),
        ]

        # C2: Full-Corpus 26,262 First-Stage Dense Retrieval + fam_pred_soft (for Dense retriever)
        if ret_name == "Dense":
            for fc_tag, idx_key, sc_key in [
                ("2e_HyDE_FullCorpus26k + fam_soft", "hyde_top100_idx", "hyde_top100_scores"),
                ("2f_Query2doc_FullCorpus26k + fam_soft", "q2d_top100_idx", "q2d_top100_scores"),
            ]:
                fc_idx = h_npz[idx_key].astype(np.int32)
                fc_base = minmax_per_row(h_npz[sc_key].astype(np.float32))
                fc_cs6 = oof_s6[fc_idx]
                fc_fam = np.zeros_like(fc_base, dtype=np.float32)
                fc_vm = fc_cs6 >= 0
                fc_fam[fc_vm] = oof_q_probs[rids[fc_vm], fc_cs6[fc_vm]]
                cfgs.append((fc_tag, "1 LLM", "Yes (Full 26k)", fc_base + wf * fc_fam, fc_idx))

        cfgs += [
            ("3a_Ours_O1_StructProfile_only", "1 LLM", "No (CPU 6ms)", s_ours_prof, sidx),
            ("3b_Ours_func_v3 (full)", "1 LLM", "No (CPU 6ms)", s_ours_v3, sidx),
            ("4a_Ours_CE_bge_base_distill", "0 LLM", "CE (GPU 79ms)", s_ce_base, sidx),
            ("4b_Ours_CE_v2_m3_distill", "0 LLM", "CE (GPU 293ms)", s_ce_m3, sidx),
            ("5_Ours_Hybrid (func_v3+CE)", "1 LLM+CE", "CE (GPU 79ms)", s_hyb, sidx),
        ]

        m_cache = {cn: per_query_metrics(sm, idx_m, skill_ids, h_qids, gold) for cn, _, _, sm, idx_m in cfgs}
        m_fam = m_cache["1_fam_pred_soft"]
        m_ours = m_cache["3a_Ours_O1_StructProfile_only"]

        for cn, llm_c, enc_c, _, _ in cfgs:
            m = m_cache[cn]
            _, s1 = (1.0, "") if cn.startswith(("0_", "1_")) else paired_bootstrap_p(m["R@1"], m_fam["R@1"])
            _, s5 = (1.0, "") if cn.startswith(("0_", "1_")) else paired_bootstrap_p(m["R@5"], m_fam["R@5"])
            _, s10 = (1.0, "") if cn.startswith(("0_", "1_")) else paired_bootstrap_p(m["R@10"], m_fam["R@10"])
            rows.append({
                "retriever": ret_name, "method": cn, "llm_calls": llm_c, "re_encode": enc_c,
                "R@1": float(m["R@1"].mean()), "dR1_fam": float((m["R@1"] - m_fam["R@1"]).mean()), "sig1": s1,
                "R@5": float(m["R@5"].mean()), "dR5_fam": float((m["R@5"] - m_fam["R@5"]).mean()), "sig5": s5,
                "R@10": float(m["R@10"].mean()), "dR10_fam": float((m["R@10"] - m_fam["R@10"]).mean()), "sig10": s10,
                "MRR@10": float(m["MRR@10"].mean()), "fail@10": float(m["fail@10"].mean()),
            })

        base_list = [
            "2a_HyDE_Dense (Top-100 rerank)",
            "2b_Query2doc_Dense (Top-100 rerank)",
            "2c_HyDE_BM25 (unstructured lex)",
            "2d_Query2doc_BM25 (q+doc lex)",
        ]
        if ret_name == "Dense":
            base_list += [
                "2e_HyDE_FullCorpus26k + fam_soft",
                "2f_Query2doc_FullCorpus26k + fam_soft",
            ]
        for bname in base_list:
            mb = m_cache[bname]
            p1, sg1 = paired_bootstrap_p(m_ours["R@1"], mb["R@1"])
            p5, sg5 = paired_bootstrap_p(m_ours["R@5"], mb["R@5"])
            p10, sg10 = paired_bootstrap_p(m_ours["R@10"], mb["R@10"])
            pmrr, sgmrr = paired_bootstrap_p(m_ours["MRR@10"], mb["MRR@10"])
            cmp_rows.append({
                "retriever": ret_name, "ours": "3a_Ours_O1_StructProfile_only", "baseline": bname,
                "dR1": float((m_ours["R@1"] - mb["R@1"]).mean()), "p1": p1, "sig1": sg1,
                "dR5": float((m_ours["R@5"] - mb["R@5"]).mean()), "p5": p5, "sig5": sg5,
                "dR10": float((m_ours["R@10"] - mb["R@10"]).mean()), "p10": p10, "sig10": sg10,
                "dMRR10": float((m_ours["MRR@10"] - mb["MRR@10"]).mean()), "pmrr": pmrr, "sigmrr": sgmrr,
            })

    df = pd.DataFrame(rows)
    dfc = pd.DataFrame(cmp_rows)
    df.to_csv(AUD / "p05_hyde_query2doc_eval.csv", index=False, encoding="utf-8-sig")
    dfc.to_csv(AUD / "p05_ours_vs_hyde_bootstrap.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P0-5 + P8(C2)：HyDE / Query2doc（同候选池重排 + 26,262 全库一阶段检索）vs 本文 $O(1)$ 结构化功能画像（Holdout-600）",
        "",
        f"> **严格受控公平对照**：所有 1-LLM 方法均使用完全相同的 `glm-5.3-flash`（`temp=0.0`）、相同的 Head+Tail 截断（400+1000 字符）、相同的 1 次/query 调用预算、相同的零元数据软领域先验 `fam_pred_soft` 及相同的固定权重 `w=0.5`（零 Holdout 调参）。",
        f"> **P8-C2 增补**：除固定同一 Top-100 候选池重打分外，新增 `2e_HyDE_FullCorpus26k` 与 `2f_Query2doc_FullCorpus26k`（在 26,262 全库向量上直接执行一阶段稠密召回再叠加 `fam_pred_soft`）。",
        "",
        "## 1. Holdout-600 总体对比表",
        "",
        "| 底座 | 方法 | LLM 调用 | 额外编码 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs fam) | MRR@10 | fail@10 |",
        "|---|---|---|---|---|---|---|---:|---:|",
    ]
    for _, r in df.iterrows():
        if r["method"].startswith(("0_", "1_")):
            md.append(
                f"| `{r['retriever']}` | `{r['method']}` | `{r['llm_calls']}` | `{r['re_encode']}` | "
                f"{r['R@1']:.4f} | {r['R@5']:.4f} | **{r['R@10']:.4f}** | {r['MRR@10']:.4f} | {r['fail@10']:.1%} |"
            )
        else:
            md.append(
                f"| `{r['retriever']}` | `{r['method']}` | `{r['llm_calls']}` | `{r['re_encode']}` | "
                f"**{r['R@1']:.4f}** ({r['dR1_fam']:+.4f} {r['sig1']}) | "
                f"{r['R@5']:.4f} ({r['dR5_fam']:+.4f} {r['sig5']}) | "
                f"**{r['R@10']:.4f}** ({r['dR10_fam']:+.4f} {r['sig10']}) | "
                f"{r['MRR@10']:.4f} | {r['fail@10']:.1%} |"
            )

    md += [
        "",
        "## 2. 直接配对检验：本文 $O(1)$ 结构化功能画像（仅画像、零重编码）vs HyDE / Query2doc（含全库 26k 召回）",
        "",
        "| 底座 | 对比基线 | ΔR@1 (sig) | ΔR@5 (sig) | ΔR@10 (sig) | ΔMRR@10 (sig) |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in dfc.iterrows():
        md.append(
            f"| `{r['retriever']}` | `{r['baseline']}` | "
            f"{r['dR1']:+.4f} ({r['sig1']}) | {r['dR5']:+.4f} ({r['sig5']}) | "
            f"**{r['dR10']:+.4f}** ({r['sig10']}) | {r['dMRR10']:+.4f} ({r['sigmrr']}) |"
        )

    out_md = AUD / "p05_hyde_query2doc_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
