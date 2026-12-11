#!/usr/bin/env python
"""P0-5 Step 3: Controlled Comparison of Query-Expansion Baselines (HyDE & Query2doc)
vs Our O(1) Structured Functional Profile (`func_v3`) & Zero-LLM Distilled CE
on Stratified Strictly Unseen Holdout-600 (100/task x 6 tasks, 100% inside Unseen-4,277).

All 1-LLM methods use:
  - Exact same LLM: `glm-5.3-flash`, temp=0.0
  - Exact same 1 LLM call/query O(1) budget
  - Exact same Head+Tail truncation (400 + 1000 chars)
  - Exact same 100% metadata-free Soft Domain Prior `fam_pred_soft`
  - Exact same linear fusion weight `w = 0.5` (zero tuning on Holdout-600!)
"""
from __future__ import annotations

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
)
from val_query_profile_o1 import TOKEN_RE, paired_bootstrap_p, per_query_metrics, score_profile_match


def main() -> None:
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    gold, qtext = load_instances(SR)

    oof_sfam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    oof_q_probs = np.load(AUD / "_oof_pred_query_probs_5fold.npy")
    q_classes = np.load(AUD / "_oof_pred_query_classes.npy", allow_pickle=True).astype(str).tolist()
    sfam_to_6 = {c: i for i, c in enumerate(q_classes)}
    oof_s6 = np.array([sfam_to_6.get(f, -1) for f in oof_sfam], dtype=np.int32)

    exec_scores = compute_executability_scores(corpus)
    pred_api_map = load_pred_api_map(AUD / "bc_predicted_apis_glm53flash.jsonl")

    # Load Holdout-600 profiles & HyDE docs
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

    # Load Qwen3-0.6B HyDE & Query2doc scores from V100
    h_npz = np.load(AUD / "p05_hyde_q2d_qwen3_scores.npz", allow_pickle=True)
    h_qids = [str(q) for q in h_npz["qids"]]
    hq2i = {q: i for i, q in enumerate(h_qids)}
    hyde_enc_ms = float(h_npz["hyde_encode_ms_per_q"][0])
    q2d_enc_ms = float(h_npz["q2d_encode_ms_per_q"][0])

    # Load CE distilled scores
    ce_base_npz = np.load(AUD / "ce_distill_pkg" / "ce_bge_base_unseen4200_scores.npz", allow_pickle=True)
    ce_base_map = {(str(q), int(si)): float(sc) for q, si, sc in zip(ce_base_npz["qids"], ce_base_npz["sis"], ce_base_npz["dist_scores"])}
    ce_m3_npz = np.load(AUD / "ce_distill_pkg" / "ce_bge_v2_m3_unseen4200_scores.npz", allow_pickle=True)
    ce_m3_map = {(str(q), int(si)): float(sc) for q, si, sc in zip(ce_m3_npz["qids"], ce_m3_npz["sis"], ce_m3_npz["dist_scores"])}

    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]

    # Build expanded Query2doc text map for BM25 Query2doc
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
        tasks_all = np.array([str(t) for t in d["tasks"]])
        idx_all = d["indices"].astype(np.int32)
        raw_all = d["scores"].astype(np.float32)
        qid2r = {q: i for i, q in enumerate(qids_all)}

        sel = np.array([qid2r[q] for q in h_qids], dtype=np.int32)
        stasks = tasks_all[sel]
        sidx = idx_all[sel]
        sbase = minmax_per_row(raw_all[sel])

        # Metadata-free soft family prior
        cand_s6 = oof_s6[sidx]
        sfam_soft = np.zeros_like(sbase, dtype=np.float32)
        vm = cand_s6 >= 0
        rids = np.broadcast_to(sel[:, None], sidx.shape)
        sfam_soft[vm] = oof_q_probs[rids[vm], cand_s6[vm]]
        s_fam = sbase + wf * sfam_soft

        # Baseline 1: HyDE Dense (Qwen3-0.6B re-encoded) fused with s_fam
        hyde_raw = h_npz[hyde_key].astype(np.float32)
        hyde_norm = minmax_per_row(hyde_raw)
        s_hyde_dense = s_fam + 0.5 * hyde_norm

        # Baseline 2: Query2doc Dense (Qwen3-0.6B re-encoded q+hyde_doc) fused with s_fam
        q2d_raw = h_npz[q2d_key].astype(np.float32)
        q2d_norm = minmax_per_row(q2d_raw)
        s_q2d_dense = s_fam + 0.5 * q2d_norm

        # Baseline 3: Query2doc BM25 (q + hyde_doc lexical BM25) fused with s_fam
        q2d_bm25 = minmax_per_row(compute_bm25_topk(corpus, h_qids, q2d_text_map, sidx))
        s_q2d_bm25 = s_fam + 0.5 * q2d_bm25

        # Baseline 4: HyDE-only BM25 (unstructured hyde_doc lexical match) fused with s_fam
        hyde_bm25 = minmax_per_row(compute_bm25_topk(corpus, h_qids, hyde_only_text_map, sidx))
        s_hyde_bm25 = s_fam + 0.5 * hyde_bm25

        # Ours 1: O(1) Structured Functional Profile ONLY (pmat_norm, 1 LLM, 0 GPU re-encode!)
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

        # Ours 2: Full func_v3 (profile + func_v2)
        bc_m = (stasks == "bigcodebench")[:, None]
        exec_ind = np.where(bc_m, (exec_scores[sidx] > 0).astype(np.float32), 0.0).astype(np.float32)
        constr_m, _ = compute_constraint_matrix(corpus, h_qids, qtext, sidx)
        pred_api_m = compute_pred_api_cov_matrix(corpus, h_qids, sidx, pred_api_map)
        func_v2 = exec_ind + constr_m + pred_api_m
        s_ours_v3 = s_fam + 0.5 * pmat_n + 0.15 * func_v2

        # Ours 3: Distilled CE (0 LLM!)
        ord_f = np.argsort(-s_fam, axis=1)

        def build_ce(cmap):
            dn = np.zeros_like(s_fam, dtype=np.float32)
            t20 = np.zeros_like(s_fam, dtype=bool)
            for r, qid in enumerate(h_qids):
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
            return s_fam + np.where(t20, 5.0, 0.0).astype(np.float32) + 0.5 * dn, dn

        s_ce_base, dn_base = build_ce(ce_base_map)
        s_ce_m3, _ = build_ce(ce_m3_map)
        s_hyb = s_ours_v3 + 0.5 * dn_base

        # Also evaluate standalone full-corpus HyDE Dense & Query2doc Dense (only for Dense)
        cfgs = [
            ("0_base", "0 LLM", "No", sbase),
            ("1_fam_pred_soft", "0 LLM", "No", s_fam),
            ("2a_HyDE_Dense (Qwen3 re-encode)", "1 LLM", "Yes (GPU)", s_hyde_dense),
            ("2b_Query2doc_Dense (Qwen3 re-encode)", "1 LLM", "Yes (GPU)", s_q2d_dense),
            ("2c_HyDE_BM25 (unstructured lex)", "1 LLM", "No (CPU)", s_hyde_bm25),
            ("2d_Query2doc_BM25 (q+doc lex)", "1 LLM", "No (CPU)", s_q2d_bm25),
            ("3a_Ours_O1_StructProfile_only", "1 LLM", "No (CPU 6ms)", s_ours_prof),
            ("3b_Ours_func_v3 (full)", "1 LLM", "No (CPU 6ms)", s_ours_v3),
            ("4a_Ours_CE_bge_base_distill", "0 LLM", "CE (GPU 79ms)", s_ce_base),
            ("4b_Ours_CE_v2_m3_distill", "0 LLM", "CE (GPU 293ms)", s_ce_m3),
            ("5_Ours_Hybrid (func_v3+CE)", "1 LLM+CE", "CE (GPU 79ms)", s_hyb),
        ]

        m_cache = {cn: per_query_metrics(sm, sidx, skill_ids, h_qids, gold) for cn, _, _, sm in cfgs}
        m_fam = m_cache["1_fam_pred_soft"]
        m_ours = m_cache["3a_Ours_O1_StructProfile_only"]
        m_v3 = m_cache["3b_Ours_func_v3 (full)"]

        for cn, llm_c, enc_c, _ in cfgs:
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

        # Direct head-to-head: Ours O(1) Structured Profile vs HyDE / Query2doc baselines!
        for bname in [
            "2a_HyDE_Dense (Qwen3 re-encode)",
            "2b_Query2doc_Dense (Qwen3 re-encode)",
            "2c_HyDE_BM25 (unstructured lex)",
            "2d_Query2doc_BM25 (q+doc lex)",
        ]:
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
        "# P0-5：HyDE / Query2doc 查询扩展基线 vs 本文 $O(1)$ 结构化功能画像对照（Holdout-600）",
        "",
        f"> **严格受控公平对照**：所有 1-LLM 方法均使用完全相同的 `glm-5.3-flash`（`temp=0.0`）、相同的 Head+Tail 截断（400+1000 字符）、相同的 1 次/query 调用预算、相同的零元数据软领域先验 `fam_pred_soft` 及相同的固定权重 `w=0.5`（零 Holdout 调参）。",
        f"> 实测 HyDE API 均值延迟 `{np.mean(hyde_lats):.0f} ms/q`（P50 `{np.median(hyde_lats):.0f} ms`，均消耗 prompt `{np.mean(hyde_ptoks):.0f}` / completion `{np.mean(hyde_ctoks):.0f}` tokens），Qwen3-0.6B GPU 重编码额外消耗 HyDE `{hyde_enc_ms:.1f} ms/q` / Query2doc `{q2d_enc_ms:.1f} ms/q`。",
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
        "## 2. 直接配对检验：本文 $O(1)$ 结构化功能画像（仅画像、零重编码）vs HyDE / Query2doc",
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
