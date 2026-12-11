#!/usr/bin/env python
"""P1-1a: Expanded End-to-End Downstream Agent Intervention Evaluation
on the exact same 200 strictly unseen stratified queries (50/task x 4 tasks:
medcalcbench, logicbench, theoremqa, champ), reusing all 994 cached runs from
`e2e_agent_runs_glm53flash.jsonl` and adding:
  - Oracle_Gold               : True causal upper bound (inject benchmark gold skill(s))
  - Dense_Rerank_Top1         : Top-1 only injection on Dense_Rerank
  - SkillSight_Rerank_Top1    : Top-1 only injection on SkillSight_Rerank
  - SkillSight_Rerank_AdaptK  : Task-agnostic score-gap adaptive Top-K cutoff
                                (Top-1 when Rank-1 dominance gap >= 0.25 else Top-3)
Reports exact two-sided McNemar paired tests + 10,000-iter paired bootstrap,
per-task breakdown, and causal Oracle-Gold vs Zero-Skill intervention gap!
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--gap-tau", type=float, default=0.25)
    ap.add_argument("--out-jsonl", default=str(AUD / "e2e_agent_runs_glm53flash.jsonl"))
    args = ap.parse_args()

    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}
    gold_skills, qtext = load_instances(SR)
    eval_meta = load_eval_data()
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)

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

    rng = np.random.default_rng(2026)
    sample_qids: List[str] = []
    for tk in E2E_TASKS:
        pool = sorted([q for q, t in zip(all_qids, all_tasks) if t == tk and q in unseen_set and q in eval_meta])
        chosen = sorted(rng.choice(pool, size=min(50, len(pool)), replace=False).tolist())
        sample_qids.extend(chosen)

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
            fam = (oof_fam[idx_r] == tk).astype(np.float32)
            s_fam = s_base + wf * fam

            prof = prof_map.get(qid, {})
            p_raw = np.array([score_profile_match(prof, skill_heads[int(si)], skill_fulls[int(si)], skill_toks[int(si)]) for si in idx_r], dtype=np.float32)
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
                if rel_gap >= args.gap_tau:
                    cond_skills[(qid, "SkillSight_Rerank_AdaptK")] = top3_rer[:1]
                    adapt_k_chosen[qid] = 1
                else:
                    cond_skills[(qid, "SkillSight_Rerank_AdaptK")] = top3_rer
                    adapt_k_chosen[qid] = 3

    for qid in sample_qids:
        cond_skills[(qid, "Zero_Skill")] = []
        g_idxs = [sid2idx[s] for s in sorted(gold_skills[qid]) if s in sid2idx][:3]
        cond_skills[(qid, "Oracle_Gold")] = g_idxs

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

    # Note: SkillSight_Rerank_AdaptK can directly reuse SkillSight_Rerank_Top1 (when K=1) or SkillSight_Rerank (when K=3)
    # without duplicate API calls!
    api_conds = [
        "Zero_Skill", "Dense_Base", "Dense_Rerank", "Dense_Rerank_Top1",
        "SkillSight_Base", "SkillSight_Rerank", "SkillSight_Rerank_Top1", "Oracle_Gold",
    ]

    out_path = Path(args.out_jsonl)
    cache: Dict[Tuple[str, str], str] = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok"):
                    cache[(str(o["qid"]), str(o["cond"]))] = str(o["pred"])

    todo = [(q, c) for q in sample_qids for c in api_conds if (q, c) not in cache]
    print(f"[P1-1a E2E] total={len(sample_qids)*len(api_conds)}, cached={len(cache)}, todo={len(todo)}", flush=True)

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
                sk_objs = [corpus[si] for si in cond_skills[(qid, cond)]]
                sp, up = build_agent_prompt(tk, qtext[qid], sk_objs, eval_meta[qid])
                futs[ex.submit(call_agent_llm, cfg, sp, up)] = (qid, cond)
            for fut in as_completed(futs):
                qid, cond = futs[fut]
                try:
                    pred = fut.result()
                    with lock:
                        fh.write(json.dumps({"qid": qid, "cond": cond, "ok": True, "pred": pred}, ensure_ascii=False) + "\n")
                        fh.flush()
                        cache[(qid, cond)] = pred
                        ok_c += 1
                        if ok_c % 100 == 0 or ok_c == len(todo):
                            print(f"  progress: {ok_c}/{len(todo)} ok, {err_c} err ({time.time()-t0:.1f}s)", flush=True)
                except Exception as exc:
                    with lock:
                        err_c += 1
                        if err_c <= 8:
                            print(f"  ERR {qid}/{cond}: {exc}", flush=True)

    # Populate AdaptK from cached Top1 or Top3 exact match (deterministic temperature=0.0!)
    for qid in sample_qids:
        src = "SkillSight_Rerank_Top1" if adapt_k_chosen[qid] == 1 else "SkillSight_Rerank"
        if (qid, src) in cache:
            cache[(qid, "SkillSight_Rerank_AdaptK")] = cache[(qid, src)]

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

    # Summary rows with exact McNemar paired tests
    rows = []
    for cond in conds:
        a = acc_mat[cond]
        pm_z, w_z, l_z = mcnemar_acc(a, acc_mat["Zero_Skill"])
        pb_z, sb_z = paired_bootstrap_p(a.astype(np.float32), acc_mat["Zero_Skill"].astype(np.float32))
        row = {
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

    df = pd.DataFrame(rows)
    df.to_csv(AUD / "p11_e2e_expanded_summary.csv", index=False, encoding="utf-8-sig")

    # Key head-to-head McNemar comparisons
    pairs_to_test = [
        ("Oracle_Gold", "Zero_Skill"),
        ("Dense_Rerank", "Zero_Skill"),
        ("Dense_Rerank", "Dense_Base"),
        ("Dense_Rerank_Top1", "Dense_Rerank"),
        ("SkillSight_Rerank_Top1", "SkillSight_Rerank"),
        ("SkillSight_Rerank_AdaptK", "SkillSight_Rerank"),
        ("SkillSight_Rerank_AdaptK", "Zero_Skill"),
        ("SkillSight_Rerank_Top1", "Zero_Skill"),
        ("Oracle_Gold", "SkillSight_Rerank_AdaptK"),
    ]
    cmp_rows = []
    for ca, cb in pairs_to_test:
        pm, w, l = mcnemar_acc(acc_mat[ca], acc_mat[cb])
        pb, _ = paired_bootstrap_p(acc_mat[ca].astype(np.float32), acc_mat[cb].astype(np.float32))
        cmp_rows.append({
            "cond_A": ca, "cond_B": cb,
            "Acc_A": float(acc_mat[ca].mean()), "Acc_B": float(acc_mat[cb].mean()),
            "dAcc": float(acc_mat[ca].mean() - acc_mat[cb].mean()),
            "win_loss": f"+{w}/-{l}", "mcnemar_p": pm, "mcnemar_sig": p_sig(pm), "boot_p": pb,
        })
    dfc = pd.DataFrame(cmp_rows)
    dfc.to_csv(AUD / "p11_e2e_mcnemar_tests.csv", index=False, encoding="utf-8-sig")

    k1_cnt = sum(1 for v in adapt_k_chosen.values() if v == 1)
    k1_med = sum(1 for q in sample_qids if all_tasks[qid2r[q]] == "medcalcbench" and adapt_k_chosen[q] == 1)

    md = [
        "# P1-1a：端到端下游智能体干预验证拓展（含 Oracle-Gold 因果上界、Top-1 / 自适应 Top-K 与 McNemar 配对检验）",
        "",
        f"> **评测集**：严格未见 `Unseen-4,277` 分层随机 `200` 条（4 任务 × 50），同一执行智能体 `glm-5.3-flash`（`temp=0.0`），确定性客观判分。",
        f"> **自适应截断规则**（任务无关，纯分数差驱动）：当 Rank-1 与 Rank-2 归一化优势差 `Δ_12 / (s_1 - s_10) >= {args.gap_tau}` 时仅注入 Top-1（避免近邻 FM 干扰），否则注入 Top-3。实际有 `{k1_cnt}/200` 条触发 Top-1（其中 `medcalcbench` 触发 `{k1_med}/50` 条）。",
        "",
        "## 1. 9 条件端到端准确率与分任务拆解",
        "",
        "| 条件 | 平均注入 K | 检索 Recall | 检索 Hit | **Agent 准确率** (Δ vs Zero, McNemar) | medcalc | logic | theorem | champ |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        ds = "-" if r["condition"] == "Zero_Skill" else f"{r['dAcc_vs_Zero']*100:+.1f}pp ({r['win_loss_vs_Zero']}, p={r['mcnemar_p_vs_Zero']:.4f} {r['mcnemar_sig_vs_Zero']})"
        md.append(
            f"| `{r['condition']}` | {r['avg_K']:.2f} | {r['Ret_Recall']:.3f} | {r['Ret_Hit']:.3f} | "
            f"**{r['Agent_Acc']:.1%}** ({ds}) | "
            f"{r['Acc_medcalcbench']:.1%} | {r['Acc_logicbench']:.1%} | {r['Acc_theoremqa']:.1%} | {r['Acc_champ']:.1%} |"
        )

    md += [
        "",
        "## 2. 关键对比精确 McNemar 配对检验",
        "",
        "| 条件 A | 条件 B | Acc A | Acc B | ΔAcc | 胜/负 | McNemar p (sig) |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for _, r in dfc.iterrows():
        md.append(
            f"| `{r['cond_A']}` | `{r['cond_B']}` | {r['Acc_A']:.1%} | {r['Acc_B']:.1%} | "
            f"**{r['dAcc']*100:+.1f}pp** | {r['win_loss']} | {r['mcnemar_p']:.4f} ({r['mcnemar_sig']}) |"
        )

    out_md = AUD / "p11_e2e_expanded_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
