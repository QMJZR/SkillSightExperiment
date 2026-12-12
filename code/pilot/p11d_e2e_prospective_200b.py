#!/usr/bin/env python
"""P1-1d: Strictly Prospective Out-of-Sample Replication of Adaptive Top-K (frozen tau=0.25)
and Metadata-Free fam_pred_soft E2E Agent Intervention on a completely disjoint Unseen-200B split
(50/task x 4 tasks = 200 fresh queries, zero overlap with Val-200, Train-1,123, AND Unseen-200A),
plus pooled n=400 (100/task x 4 tasks) exact McNemar analysis.

Addresses the post-hoc design review concern:
  - gap_tau = 0.25 is frozen before touching Unseen-200B.
  - Stage 1 uses 100% metadata-free bidirectional OOF `fam_pred_soft`.
  - Runs 8 API conditions (1,600 calls, reusing Top1/Top3 for AdaptK) with deterministic temp=0.0.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL = BASE / "标注"
SR = Path(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight"
    r"\复现实验\SkillSight复现\third_party\SR-Agents-main"
)
sys.path.insert(0, str(AUD))

from e2e_agent_eval import (
    E2E_TASKS,
    build_agent_prompt,
    call_agent_llm,
    grade_answer,
    load_eval_data,
)
from rerank import load_corpus, load_instances
from val_query_profile_o1 import TOKEN_RE, paired_bootstrap_p, score_profile_match


def mcnemar_acc(acc_a: np.ndarray, acc_b: np.ndarray) -> Tuple[float, int, int]:
    """Exact two-sided McNemar test on binary correctness vectors (1=correct)."""
    a_win = int(((acc_a == 1) & (acc_b == 0)).sum())
    b_win = int(((acc_a == 0) & (acc_b == 1)).sum())
    n = a_win + b_win
    if n == 0:
        return 1.0, a_win, b_win
    p = float(binomtest(min(a_win, b_win), n=n, p=0.5, alternative="two-sided").pvalue)
    return p, a_win, b_win


def p_sig(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def compute_fam_pred_soft(
    q_row: int,
    idx_r: np.ndarray,
    oof_q_probs: np.ndarray,
    q_cls2i: Dict[str, int],
    oof_skill_fam: np.ndarray,
) -> np.ndarray:
    """100% metadata-free bidirectional OOF soft domain match: sum_f P_OOF(f|q) * I[f_hat_OOF(s)==f]."""
    probs = oof_q_probs[q_row]
    fams = oof_skill_fam[idx_r]
    out = np.zeros(len(idx_r), dtype=np.float32)
    for j, f in enumerate(fams):
        ci = q_cls2i.get(str(f))
        if ci is not None:
            out[j] = float(probs[ci])
    return out


def build_split_conds(
    sample_qids: List[str],
    use_soft_fam: bool,
    gap_tau: float,
    qid2r: Dict[str, int],
    all_tasks: np.ndarray,
    d_den: dict,
    d_ss: dict,
    oof_fam: np.ndarray,
    oof_q_probs: np.ndarray,
    q_cls2i: Dict[str, int],
    prof_map: Dict[str, dict],
    dist_map: Dict[Tuple[str, int], float],
    skill_heads: List[str],
    skill_fulls: List[str],
    skill_toks: List[set],
    gold_skills: Dict[str, set],
    sid2idx: Dict[str, int],
) -> Tuple[Dict[Tuple[str, str], List[int]], Dict[str, int]]:
    cond_skills: Dict[Tuple[str, str], List[int]] = {}
    adapt_k_chosen: Dict[str, int] = {}

    for rname, d_npz, wf in [("Dense", d_den, 1.0), ("SkillSight", d_ss, 2.0)]:
        for qid in sample_qids:
            r = qid2r[qid]
            tk = str(all_tasks[r])
            idx_r = d_npz["indices"][r].astype(np.int32)
            raw_r = d_npz["scores"][r].astype(np.float32)
            lo, hi = float(raw_r.min()), float(raw_r.max())
            s_base = (raw_r - lo) / (hi - lo) if hi - lo > 1e-8 else np.full_like(raw_r, 0.5)

            if use_soft_fam:
                fam = compute_fam_pred_soft(r, idx_r, oof_q_probs, q_cls2i, oof_fam)
            else:
                fam = (oof_fam[idx_r] == tk).astype(np.float32)
            s_fam = s_base + wf * fam

            prof = prof_map.get(qid, {})
            p_raw = np.array(
                [score_profile_match(prof, skill_heads[int(si)], skill_fulls[int(si)], skill_toks[int(si)]) for si in idx_r],
                dtype=np.float32,
            )
            plo, phi = float(p_raw.min()), float(p_raw.max())
            p_norm = (p_raw - plo) / (phi - plo) if phi - plo > 1e-8 else np.zeros_like(p_raw)

            ord_f = np.argsort(-s_fam)
            ce_norm = np.zeros_like(s_base)
            t20_c = ord_f[:20]
            ce_v = np.array([dist_map.get((qid, int(idx_r[int(c)])), 0.0) for c in t20_c], dtype=np.float32)
            clo, chi = float(ce_v.min()), float(ce_v.max())
            ce_norm[t20_c] = (ce_v - clo) / (chi - clo) if chi - clo > 1e-8 else 0.5

            s_hyb = s_fam + 0.5 * p_norm + 0.5 * ce_norm
            ord_h = np.argsort(-s_hyb)
            top3_base = [int(idx_r[int(c)]) for c in np.argsort(-raw_r)[:3]]
            top3_rer = [int(idx_r[int(c)]) for c in ord_h[:3]]

            cond_skills[(qid, f"{rname}_Base")] = top3_base
            cond_skills[(qid, f"{rname}_Rerank")] = top3_rer
            cond_skills[(qid, f"{rname}_Rerank_Top1")] = top3_rer[:1]

            if rname == "SkillSight":
                s_sorted = s_hyb[ord_h[:10]]
                denom = max(float(s_sorted[0] - s_sorted[-1]), 1e-6)
                rel_gap = float(s_sorted[0] - s_sorted[1]) / denom
                if rel_gap >= gap_tau:
                    cond_skills[(qid, "SkillSight_Rerank_AdaptK")] = top3_rer[:1]
                    adapt_k_chosen[qid] = 1
                else:
                    cond_skills[(qid, "SkillSight_Rerank_AdaptK")] = top3_rer
                    adapt_k_chosen[qid] = 3

    for qid in sample_qids:
        cond_skills[(qid, "Zero_Skill")] = []
        g_idxs = [sid2idx[s] for s in sorted(gold_skills[qid]) if s in sid2idx][:3]
        cond_skills[(qid, "Oracle_Gold")] = g_idxs

    return cond_skills, adapt_k_chosen


def summarize_split(
    split_name: str,
    sample_qids: List[str],
    conds: List[str],
    cond_skills: Dict[Tuple[str, str], List[int]],
    cache: Dict[Tuple[str, str], str],
    qid2r: Dict[str, int],
    all_tasks: np.ndarray,
    gold_skills: Dict[str, set],
    skill_ids: List[str],
    eval_meta: Dict[str, dict],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    tasks_s = np.array([str(all_tasks[qid2r[q]]) for q in sample_qids])
    acc_mat, rk_mat, hit_mat = {}, {}, {}
    for cond in conds:
        acc = np.zeros(len(sample_qids), dtype=np.int32)
        rk = np.zeros(len(sample_qids), dtype=np.float32)
        hit = np.zeros(len(sample_qids), dtype=np.float32)
        for i, qid in enumerate(sample_qids):
            tk = str(tasks_s[i])
            gset = gold_skills[qid]
            inj = [skill_ids[si] for si in cond_skills[(qid, cond)]]
            if gset:
                rk[i] = len(gset & set(inj)) / len(gset)
                hit[i] = 1.0 if (gset & set(inj)) else 0.0
            pred = cache.get((qid, cond), "")
            acc[i] = grade_answer(tk, pred, eval_meta[qid])
        acc_mat[cond] = acc
        rk_mat[cond] = rk
        hit_mat[cond] = hit

    rows = []
    for cond in conds:
        a = acc_mat[cond]
        pm_z, w_z, l_z = mcnemar_acc(a, acc_mat["Zero_Skill"])
        pb_z, _ = paired_bootstrap_p(a.astype(np.float32), acc_mat["Zero_Skill"].astype(np.float32))
        row = {
            "split": split_name,
            "n": len(sample_qids),
            "condition": cond,
            "avg_K": float(np.mean([len(cond_skills[(q, cond)]) for q in sample_qids])),
            "Ret_Recall": float(rk_mat[cond].mean()),
            "Ret_Hit": float(hit_mat[cond].mean()),
            "Agent_Acc": float(a.mean()),
            "dAcc_vs_Zero": float(a.mean() - acc_mat["Zero_Skill"].mean()),
            "mcnemar_p_vs_Zero": pm_z,
            "mcnemar_sig_vs_Zero": "" if cond == "Zero_Skill" else p_sig(pm_z),
            "win_loss_vs_Zero": f"+{w_z}/-{l_z}",
            "boot_p_vs_Zero": pb_z,
        }
        for tk in E2E_TASKS:
            m = tasks_s == tk
            row[f"Acc_{tk}"] = float(a[m].mean())
        rows.append(row)

    pairs_to_test = [
        ("Oracle_Gold", "Zero_Skill"),
        ("Dense_Rerank", "Zero_Skill"),
        ("Dense_Rerank", "Dense_Base"),
        ("Dense_Rerank_Top1", "Zero_Skill"),
        ("SkillSight_Rerank", "Zero_Skill"),
        ("SkillSight_Rerank_AdaptK", "Zero_Skill"),
        ("SkillSight_Rerank_AdaptK", "SkillSight_Rerank"),
        ("SkillSight_Rerank_Top1", "SkillSight_Rerank"),
        ("Oracle_Gold", "SkillSight_Rerank_AdaptK"),
    ]
    cmp_rows = []
    for ca, cb in pairs_to_test:
        pm, w, l = mcnemar_acc(acc_mat[ca], acc_mat[cb])
        pb, _ = paired_bootstrap_p(acc_mat[ca].astype(np.float32), acc_mat[cb].astype(np.float32))
        cmp_rows.append({
            "split": split_name,
            "n": len(sample_qids),
            "cond_A": ca, "cond_B": cb,
            "Acc_A": float(acc_mat[ca].mean()), "Acc_B": float(acc_mat[cb].mean()),
            "dAcc": float(acc_mat[ca].mean() - acc_mat[cb].mean()),
            "win_loss": f"+{w}/-{l}", "mcnemar_p": pm, "mcnemar_sig": p_sig(pm), "boot_p": pb,
        })

    return pd.DataFrame(rows), pd.DataFrame(cmp_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--gap-tau", type=float, default=0.25)
    ap.add_argument("--out-jsonl", default=str(AUD / "e2e_agent_runs_prospective200b_glm53flash.jsonl"))
    args = ap.parse_args()

    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}
    gold_skills, qtext = load_instances(SR)
    eval_meta = load_eval_data()

    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    oof_q_probs = np.load(AUD / "_oof_pred_query_probs_5fold.npy").astype(np.float32)
    q_classes = np.load(AUD / "_oof_pred_query_classes.npy", allow_pickle=True).astype(str).tolist()
    q_cls2i = {c: i for i, c in enumerate(q_classes)}

    with gzip.open(AUD / "ce_distill_pkg" / "ce_distill_data.json.gz", "rt", encoding="utf-8") as fh:
        unseen_set = set(json.load(fh)["eval_unseen_qids"])

    sc_npz = np.load(AUD / "ce_distill_pkg" / "ce_bge_base_unseen4200_scores.npz", allow_pickle=True)
    dist_map: Dict[Tuple[str, int], float] = {
        (str(q), int(si)): float(d)
        for q, si, d in zip(sc_npz["qids"], sc_npz["sis"], sc_npz["dist_scores"])
    }
    prof_map: Dict[str, dict] = {}
    for ln in (AUD / "sra5400_query_profiles_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok") and isinstance(o.get("profile"), dict):
                prof_map[str(o["query_id"])] = o["profile"]

    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]

    d_den = np.load(LBL / "dense_top100_8k.npz", allow_pickle=True)
    d_ss = np.load(AUD / "skillsight_top100.npz", allow_pickle=True)
    all_qids = [str(q) for q in d_den["query_ids"]]
    all_tasks = np.array([str(t) for t in d_den["tasks"]])
    qid2r = {q: i for i, q in enumerate(all_qids)}

    # Reconstruct exact Unseen-200A (seed 2026) and sample disjoint Unseen-200B (seed 2027)
    rng_a = np.random.default_rng(2026)
    qids_a: List[str] = []
    for tk in E2E_TASKS:
        pool = sorted([q for q, t in zip(all_qids, all_tasks) if t == tk and q in unseen_set and q in eval_meta])
        chosen = sorted(rng_a.choice(pool, size=min(50, len(pool)), replace=False).tolist())
        qids_a.extend(chosen)
    set_a = set(qids_a)

    rng_b = np.random.default_rng(2027)
    qids_b: List[str] = []
    for tk in E2E_TASKS:
        pool_rem = sorted([q for q, t in zip(all_qids, all_tasks) if t == tk and q in unseen_set and q in eval_meta and q not in set_a])
        assert len(pool_rem) >= 50, f"Not enough remaining unseen queries for {tk}: {len(pool_rem)}"
        chosen = sorted(rng_b.choice(pool_rem, size=50, replace=False).tolist())
        qids_b.extend(chosen)
    assert len(set(qids_a) & set(qids_b)) == 0, "Overlap between Unseen-200A and Unseen-200B!"
    print(f"[P1-1d Prospective] Unseen-200A={len(qids_a)}, Unseen-200B={len(qids_b)}, overlap=0", flush=True)

    cond_skills_b, adapt_k_b = build_split_conds(
        qids_b, True, args.gap_tau, qid2r, all_tasks, d_den, d_ss,
        oof_fam, oof_q_probs, q_cls2i, prof_map, dist_map,
        skill_heads, skill_fulls, skill_toks, gold_skills, sid2idx,
    )

    conds = [
        "Zero_Skill",
        "Dense_Base",
        "Dense_Rerank",
        "Dense_Rerank_Top1",
        "SkillSight_Base",
        "SkillSight_Rerank",
        "SkillSight_Rerank_Top1",
        "SkillSight_Rerank_AdaptK",
        "Oracle_Gold",
    ]
    api_conds = [c for c in conds if c != "SkillSight_Rerank_AdaptK"]

    out_path = Path(args.out_jsonl)
    cache_b: Dict[Tuple[str, str], str] = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok"):
                    cache_b[(str(o["qid"]), str(o["cond"]))] = str(o["pred"])

    todo = [(q, c) for q in qids_b for c in api_conds if (q, c) not in cache_b]
    print(f"[P1-1d Prospective] total={len(qids_b)*len(api_conds)}, cached={len(cache_b)}, todo={len(todo)}", flush=True)

    if todo:
        cfg_all = json.loads((BASE / "llm" / "providers.json").read_text(encoding="utf-8"))
        cfg = dict(cfg_all["glm"])
        cfg["model"] = "glm-5.3-flash"
        cfg["_resolved_key"] = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
        if not cfg["_resolved_key"]:
            raise RuntimeError("Missing OPENCODE_KEY")
        lock = threading.Lock()
        ok_c, err_c = 0, 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex, out_path.open("a", encoding="utf-8") as fh:
            futs = {}
            for qid, cond in todo:
                tk = str(all_tasks[qid2r[qid]])
                sk_objs = [corpus[si] for si in cond_skills_b[(qid, cond)]]
                sp, up = build_agent_prompt(tk, qtext[qid], sk_objs, eval_meta[qid])
                futs[ex.submit(call_agent_llm, cfg, sp, up)] = (qid, cond)
            for fut in as_completed(futs):
                qid, cond = futs[fut]
                try:
                    pred = fut.result()
                    with lock:
                        fh.write(json.dumps({"qid": qid, "cond": cond, "ok": True, "pred": pred}, ensure_ascii=False) + "\n")
                        fh.flush()
                        cache_b[(qid, cond)] = pred
                        ok_c += 1
                        if ok_c % 100 == 0 or ok_c == len(todo):
                            print(f"  progress: {ok_c}/{len(todo)} ok, {err_c} err ({time.time()-t0:.1f}s)", flush=True)
                except Exception as exc:
                    with lock:
                        err_c += 1
                        if err_c <= 8:
                            print(f"  ERR {qid}/{cond}: {exc}", flush=True)

    for qid in qids_b:
        src = "SkillSight_Rerank_Top1" if adapt_k_b[qid] == 1 else "SkillSight_Rerank"
        if (qid, src) in cache_b:
            cache_b[(qid, "SkillSight_Rerank_AdaptK")] = cache_b[(qid, src)]

    # Evaluate Prospective Unseen-200B alone
    df_b, dfc_b = summarize_split(
        "Prospective_200B", qids_b, conds, cond_skills_b, cache_b,
        qid2r, all_tasks, gold_skills, skill_ids, eval_meta,
    )

    # Also load Unseen-200A cache for Pooled n=400 summary
    cond_skills_a, adapt_k_a = build_split_conds(
        qids_a, False, args.gap_tau, qid2r, all_tasks, d_den, d_ss,
        oof_fam, oof_q_probs, q_cls2i, prof_map, dist_map,
        skill_heads, skill_fulls, skill_toks, gold_skills, sid2idx,
    )
    cache_a: Dict[Tuple[str, str], str] = {}
    p_a = AUD / "e2e_agent_runs_glm53flash.jsonl"
    for ln in p_a.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok"):
                cache_a[(str(o["qid"]), str(o["cond"]))] = str(o["pred"])
    for qid in qids_a:
        src = "SkillSight_Rerank_Top1" if adapt_k_a[qid] == 1 else "SkillSight_Rerank"
        if (qid, src) in cache_a:
            cache_a[(qid, "SkillSight_Rerank_AdaptK")] = cache_a[(qid, src)]

    cond_skills_pool = {**cond_skills_a, **cond_skills_b}
    cache_pool = {**cache_a, **cache_b}
    qids_pool = qids_a + qids_b
    df_p, dfc_p = summarize_split(
        "Pooled_400", qids_pool, conds, cond_skills_pool, cache_pool,
        qid2r, all_tasks, gold_skills, skill_ids, eval_meta,
    )

    df_all = pd.concat([df_b, df_p], ignore_index=True)
    dfc_all = pd.concat([dfc_b, dfc_p], ignore_index=True)
    df_all.to_csv(AUD / "p11d_e2e_prospective_summary.csv", index=False, encoding="utf-8-sig")
    dfc_all.to_csv(AUD / "p11d_e2e_prospective_mcnemar.csv", index=False, encoding="utf-8-sig")

    k1_b = sum(1 for v in adapt_k_b.values() if v == 1)
    k1_b_med = sum(1 for q in qids_b if all_tasks[qid2r[q]] == "medcalcbench" and adapt_k_b[q] == 1)

    md = [
        "# P1-1d：自适应 Top-K（冻结 τ=0.25）与零元数据 `fam_pred_soft` 前瞻性复现（Unseen-200B & Pooled-400）",
        "",
        "> **前瞻性复现设计**：`Unseen-200B` 从 `Unseen-4,277` 中排除 `Unseen-200A` 后按任务分层随机抽取 200 条（4 任务 × 50，seed=2027，与 `Val-200`、`Train-1,123`、`Unseen-200A` 严格零交集）。",
        f"> **严格冻结参数**：阈值 `τ = {args.gap_tau}` 沿用前序实验设定且未在 `Unseen-200B` 上做任何调参；Stage 1 全程使用 100% 零元数据双向 OOF `fam_pred_soft`。在 `Unseen-200B` 上共有 `{k1_b}/200` 条触发 Top-1（其中 `medcalcbench` 触发 `{k1_b_med}/50` 条）。",
        "",
        "## 1. 严格前瞻性复现：`Unseen-200B`（n=200，50/任务）",
        "",
        "| 条件 | 平均 K | 检索 Recall | 检索 Hit | **Agent 准确率** (Δ vs Zero, McNemar) | medcalc | logic | theorem | champ |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for _, r in df_b.iterrows():
        ds = "-" if r["condition"] == "Zero_Skill" else f"{r['dAcc_vs_Zero']*100:+.1f}pp ({r['win_loss_vs_Zero']}, p={r['mcnemar_p_vs_Zero']:.4f} {r['mcnemar_sig_vs_Zero']})"
        md.append(
            f"| `{r['condition']}` | {r['avg_K']:.2f} | {r['Ret_Recall']:.3f} | {r['Ret_Hit']:.3f} | "
            f"**{r['Agent_Acc']:.1%}** ({ds}) | "
            f"{r['Acc_medcalcbench']:.1%} | {r['Acc_logicbench']:.1%} | {r['Acc_theoremqa']:.1%} | {r['Acc_champ']:.1%} |"
        )

    md += [
        "",
        "## 2. 合并大样本汇总：`Pooled-400`（Unseen-200A + Unseen-200B，n=400，100/任务）",
        "",
        "| 条件 | 平均 K | 检索 Recall | 检索 Hit | **Agent 准确率** (Δ vs Zero, McNemar) | medcalc | logic | theorem | champ |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for _, r in df_p.iterrows():
        ds = "-" if r["condition"] == "Zero_Skill" else f"{r['dAcc_vs_Zero']*100:+.1f}pp ({r['win_loss_vs_Zero']}, p={r['mcnemar_p_vs_Zero']:.4f} {r['mcnemar_sig_vs_Zero']})"
        md.append(
            f"| `{r['condition']}` | {r['avg_K']:.2f} | {r['Ret_Recall']:.3f} | {r['Ret_Hit']:.3f} | "
            f"**{r['Agent_Acc']:.1%}** ({ds}) | "
            f"{r['Acc_medcalcbench']:.1%} | {r['Acc_logicbench']:.1%} | {r['Acc_theoremqa']:.1%} | {r['Acc_champ']:.1%} |"
        )

    md += [
        "",
        "## 3. 关键配对精确 McNemar 检验（Prospective-200B & Pooled-400）",
        "",
        "| 评测集 | 条件 A | 条件 B | Acc A | Acc B | ΔAcc | 胜/负 | McNemar p (sig) |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for _, r in dfc_all.iterrows():
        md.append(
            f"| {r['split']} | `{r['cond_A']}` | `{r['cond_B']}` | {r['Acc_A']:.1%} | {r['Acc_B']:.1%} | "
            f"**{r['dAcc']*100:+.1f}pp** | {r['win_loss']} | {r['mcnemar_p']:.4f} ({r['mcnemar_sig']}) |"
        )

    out_md = AUD / "p11d_e2e_prospective_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
