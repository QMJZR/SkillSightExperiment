#!/usr/bin/env python
"""P6-1: End-to-End Downstream Agent Task Execution Verification
(Offline Retrieval Improvement -> Online Downstream Task Accuracy).

Evaluates 200 strictly unseen stratified queries (50 per task x 4 objectively
auto-gradable tasks: medcalcbench, logicbench, theoremqa, champ, sampled from
Unseen-4,277 with fixed seed=2026) across 5 controlled conditions using the exact
same Agent LLM (`glm-5.3-flash`, temp=0.0):
  - 0_Zero_Skill        : No retrieved skills provided
  - 1_Dense_Base        : Original Dense (Qwen3-0.6B) Top-3 skills
  - 2_Dense_Rerank      : Dense + Multi-Signal Function-Aware Rerank Top-3
  - 3_SkillSight_Base   : Original SkillSight Top-3 skills
  - 4_SkillSight_Rerank : SkillSight + Multi-Signal Function-Aware Rerank Top-3

Reports Retrieval R@3, Downstream Task Accuracy, 10,000-iter paired bootstrap
significance, and causal breakdown (Accuracy when Gold in Top-3 vs not).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from rerank import (
    compute_constraint_matrix,
    compute_executability_scores,
    compute_pred_api_cov_matrix,
    load_corpus,
    load_instances,
    load_pred_api_map,
    minmax_per_row,
)
from val_query_profile_o1 import AUD, BASE, LBL, SR, TOKEN_RE, paired_bootstrap_p, score_profile_match

E2E_TASKS = ["medcalcbench", "logicbench", "theoremqa", "champ"]


def load_eval_data() -> Dict[str, dict]:
    idir = SR / "data" / "bench" / "instances"
    out = {}
    for tk in E2E_TASKS:
        arr = json.loads((idir / f"{tk}.json").read_text(encoding="utf-8"))
        for o in arr:
            out[str(o["instance_id"])] = o["eval_data"]
    return out


def format_skill_block(skills: List[dict]) -> str:
    if not skills:
        return "No external skills provided. Solve the task directly using your own knowledge."
    parts = []
    for i, s in enumerate(skills, 1):
        name = str(s.get("name", s.get("skill_id", "")))
        desc = str(s.get("description", ""))[:300]
        content = str(s.get("content", ""))[:1800]
        parts.append(f"### Skill {i}: {name}\nDescription: {desc}\nContent:\n{content}")
    return "\n\n".join(parts)


def build_agent_prompt(task: str, question: str, skills: List[dict], eval_meta: dict) -> Tuple[str, str]:
    if task == "medcalcbench":
        fmt_hint = "Give ONLY the final numeric value (or exact date/score if requested), without units."
    elif task == "logicbench":
        tt = str(eval_meta.get("task_type", "")).upper()
        if tt == "MCQA":
            fmt_hint = 'Give ONLY the choice label such as "choice_1", "choice_2", "choice_3", or "choice_4".'
        else:
            fmt_hint = 'Give ONLY "yes" or "no".'
    elif task == "theoremqa":
        at = str(eval_meta.get("answer_type", "number"))
        fmt_hint = f"Give ONLY the concise final answer matching type `{at}` (e.g., integer, decimal, boolean, or list)."
    else:
        fmt_hint = "Give ONLY the concise final mathematical answer (number or simplified expression)."

    sys_prompt = (
        "You are a precise problem-solving AI agent. You are given a task query and (optionally) "
        "retrieved reference skills. Carefully check whether any retrieved skill matches the EXACT "
        "formula, theorem, logical rule, or method required; if so, follow it step-by-step. "
        "Ignore irrelevant skills.\n"
        'Respond ONLY with a valid JSON object:\n'
        '{"brief_steps": "concise calculation or reasoning", "final_answer": "exact final answer"}\n'
        f"Format rule for final_answer: {fmt_hint}"
    )
    user_prompt = f"=== RETRIEVED SKILLS ===\n{format_skill_block(skills)}\n\n=== TASK QUERY ===\n{question[:4500]}"
    return sys_prompt, user_prompt


def call_agent_llm(cfg: dict, sys_p: str, usr_p: str) -> str:
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['_resolved_key']}", "Content-Type": "application/json"}
    headers.update(cfg.get("headers") or {})
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
        ],
        "temperature": 0.0,
        "max_tokens": 1800,
    }
    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            resp.raise_for_status()
            txt = (resp.json()["choices"][0]["message"].get("content") or "").strip()
            if not txt:
                raise RuntimeError("Empty content")
            clean = re.sub(r"^```(?:json)?\s*", "", txt)
            clean = re.sub(r"\s*```$", "", clean)
            s, e = clean.find("{"), clean.rfind("}")
            if s != -1 and e > s:
                try:
                    obj = json.loads(clean[s : e + 1])
                    if "final_answer" in obj:
                        return str(obj["final_answer"]).strip()
                except Exception:
                    pass
            m = re.search(r'"final_answer"\s*:\s*"([^"]+)"', clean)
            if m:
                return m.group(1).strip()
            m2 = re.search(r'"final_answer"\s*:\s*([0-9eE\.\-\+]+)', clean)
            if m2:
                return m2.group(1).strip()
            return clean.splitlines()[-1].strip()[:80]
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def extract_first_float(s: str) -> Optional[float]:
    s_clean = s.replace(",", "").strip()
    # Handle fractions like 3/4
    mf = re.fullmatch(r"\s*([\-+]?\d+(?:\.\d+)?)\s*/\s*([\-+]?\d+(?:\.\d+)?)\s*", s_clean)
    if mf:
        den = float(mf.group(2))
        if abs(den) > 1e-12:
            return float(mf.group(1)) / den
    m = re.search(r"[\-+]?\d+(?:\.\d+)?(?:[eE][\-+]?\d+)?", s_clean)
    if m:
        try:
            return float(m.group(0))
        except Exception:
            return None
    return None


def norm_str(s: str) -> str:
    return re.sub(r"[\s\$\\\{\}\(\)]+", "", s.lower()).strip()


def grade_answer(task: str, pred: str, meta: dict) -> int:
    gold_raw = str(meta.get("answer", "")).strip()
    pred_s = str(pred).strip()
    if not pred_s:
        return 0

    if task == "medcalcbench":
        lo = meta.get("lower_limit")
        hi = meta.get("upper_limit")
        pv = extract_first_float(pred_s)
        if lo is not None and hi is not None and pv is not None:
            try:
                return 1 if (float(lo) - 1e-6 <= pv <= float(hi) + 1e-6) else 0
            except Exception:
                pass
        gv = extract_first_float(gold_raw)
        if pv is not None and gv is not None:
            return 1 if abs(pv - gv) <= max(0.05 * abs(gv), 0.05) else 0
        return 1 if norm_str(pred_s) == norm_str(gold_raw) else 0

    if task == "logicbench":
        p = pred_s.lower().strip()
        g = gold_raw.lower().strip()
        if g.startswith("choice_"):
            num = g.split("_")[-1]
            if g in p or re.search(rf"\b(?:choice[_\s]*|option[_\s]*)?{num}\b", p):
                return 1
            return 0
        # BQA yes/no
        if g in ("yes", "no"):
            m = re.search(r"\b(yes|no)\b", p)
            return 1 if (m and m.group(1) == g) else 0
        return 1 if norm_str(p) == norm_str(g) else 0

    if task == "theoremqa":
        gv = extract_first_float(gold_raw)
        pv = extract_first_float(pred_s)
        at = str(meta.get("answer_type", "")).lower()
        if ("list" not in at) and gv is not None and pv is not None:
            tol = max(0.02 * abs(gv), 0.02) if abs(gv) > 1e-6 else 1e-3
            return 1 if abs(pv - gv) <= tol else 0
        return 1 if norm_str(pred_s) == norm_str(gold_raw) else 0

    # champ
    gv = extract_first_float(gold_raw)
    pv = extract_first_float(pred_s)
    if gv is not None and pv is not None and re.fullmatch(r"[\-+]?\d+(?:\.\d+)?", gold_raw.replace(",", "").strip()):
        return 1 if abs(pv - gv) <= max(0.01 * abs(gv), 1e-4) else 0
    return 1 if norm_str(pred_s) == norm_str(gold_raw) else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-task", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-jsonl", default=str(AUD / "e2e_agent_runs_glm53flash.jsonl"))
    args = ap.parse_args()

    print("[1/4] Loading corpus, eval ground-truth, profiles, and distilled CE scores...", flush=True)
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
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

    # Fixed stratified random sample from Unseen-4,277 (50 per task x 4 = 200 queries)
    rng = np.random.default_rng(2026)
    sample_qids: List[str] = []
    for tk in E2E_TASKS:
        pool = sorted([q for q, t in zip(all_qids, all_tasks) if t == tk and q in unseen_set and q in eval_meta])
        chosen = sorted(rng.choice(pool, size=min(args.per_task, len(pool)), replace=False).tolist())
        sample_qids.extend(chosen)
    print(f"[2/4] Sampled {len(sample_qids)} strictly unseen queries ({args.per_task}/task x 4 tasks).", flush=True)

    # Precompute Top-3 skills for all 5 conditions
    cond_top3: Dict[Tuple[str, str], List[int]] = {}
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

            top3_base = [int(idx_r[int(c)]) for c in np.argsort(-raw_r)[:3]]
            top3_rer = [int(idx_r[int(c)]) for c in np.argsort(-s_hyb)[:3]]
            cond_top3[(qid, f"{rname}_Base")] = top3_base
            cond_top3[(qid, f"{rname}_Rerank")] = top3_rer

    for qid in sample_qids:
        cond_top3[(qid, "Zero_Skill")] = []

    conds = ["Zero_Skill", "Dense_Base", "Dense_Rerank", "SkillSight_Base", "SkillSight_Rerank"]

    out_path = Path(args.out_jsonl)
    cache: Dict[Tuple[str, str], str] = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok"):
                    cache[(str(o["qid"]), str(o["cond"]))] = str(o["pred"])

    todo = [(q, c) for q in sample_qids for c in conds if (q, c) not in cache]
    print(f"[3/4] Agent executions: total={len(sample_qids)*len(conds)}, cached={len(cache)}, todo={len(todo)}", flush=True)
    if todo:
        cfg_all = json.loads((BASE / "llm" / "providers.json").read_text(encoding="utf-8"))
        cfg = dict(cfg_all["glm"])
        cfg["model"] = "glm-5.3-flash"
        cfg["_resolved_key"] = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
        if not cfg["_resolved_key"]:
            raise RuntimeError("Missing OPENCODE_KEY")
        lock = threading.Lock()
        done_c, err_c = 0, 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex, out_path.open("a", encoding="utf-8") as fh:
            futs = {}
            for qid, cond in todo:
                tk = str(all_tasks[qid2r[qid]])
                sk_objs = [corpus[si] for si in cond_top3[(qid, cond)]]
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
                        done_c += 1
                        if done_c % 100 == 0 or done_c == len(todo):
                            rate = done_c / max(time.time() - t0, 1e-3)
                            print(f"  progress: {done_c}/{len(todo)} ok, {err_c} err ({time.time()-t0:.1f}s, {rate:.1f} req/s)", flush=True)
                except Exception as exc:
                    with lock:
                        err_c += 1
                        if err_c <= 8:
                            print(f"  ERROR {qid}/{cond}: {exc}", flush=True)
        print(f"  Finished runs: cached={len(cache)}/{len(sample_qids)*len(conds)}, err={err_c}", flush=True)

    print("[4/4] Grading deterministic accuracy & computing bootstrap significance...", flush=True)
    acc_mat: Dict[str, np.ndarray] = {}
    r3_mat: Dict[str, np.ndarray] = {}
    hit3_mat: Dict[str, np.ndarray] = {}
    tasks_s = np.array([str(all_tasks[qid2r[q]]) for q in sample_qids])

    for cond in conds:
        acc = np.zeros(len(sample_qids), dtype=np.float32)
        r3 = np.zeros(len(sample_qids), dtype=np.float32)
        h3 = np.zeros(len(sample_qids), dtype=np.float32)
        for i, qid in enumerate(sample_qids):
            tk = str(tasks_s[i])
            pred = cache.get((qid, cond), "")
            acc[i] = float(grade_answer(tk, pred, eval_meta[qid]))
            gs = gold_skills.get(qid, set())
            t3_sids = {skill_ids[si] for si in cond_top3[(qid, cond)]}
            if gs:
                r3[i] = len(gs & t3_sids) / len(gs)
                h3[i] = 1.0 if (gs & t3_sids) else 0.0
        acc_mat[cond] = acc
        r3_mat[cond] = r3
        hit3_mat[cond] = h3

    rows = []
    for cond in conds:
        row = {
            "condition": cond,
            "n": len(sample_qids),
            "Ret_R@3": float(r3_mat[cond].mean()),
            "Ret_Hit@3": float(hit3_mat[cond].mean()),
            "Agent_Acc": float(acc_mat[cond].mean()),
        }
        for tk in E2E_TASKS:
            mk = tasks_s == tk
            row[f"Acc_{tk}"] = float(acc_mat[cond][mk].mean())
            row[f"R3_{tk}"] = float(r3_mat[cond][mk].mean())
        if cond == "Dense_Rerank":
            p, sg = paired_bootstrap_p(acc_mat["Dense_Rerank"], acc_mat["Dense_Base"])
            row["dAcc_vs_Base"] = float((acc_mat["Dense_Rerank"] - acc_mat["Dense_Base"]).mean())
            row["p_vs_Base"] = p
            row["sig_vs_Base"] = sg
        elif cond == "SkillSight_Rerank":
            p, sg = paired_bootstrap_p(acc_mat["SkillSight_Rerank"], acc_mat["SkillSight_Base"])
            row["dAcc_vs_Base"] = float((acc_mat["SkillSight_Rerank"] - acc_mat["SkillSight_Base"]).mean())
            row["p_vs_Base"] = p
            row["sig_vs_Base"] = sg
        p0, sg0 = paired_bootstrap_p(acc_mat[cond], acc_mat["Zero_Skill"])
        row["dAcc_vs_Zero"] = float((acc_mat[cond] - acc_mat["Zero_Skill"]).mean())
        row["p_vs_Zero"] = p0
        row["sig_vs_Zero"] = sg0
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(AUD / "e2e_agent_eval_summary.csv", index=False, encoding="utf-8-sig")

    # Causal conditional accuracy across all retrieval runs (800 runs)
    hit_accs, miss_accs = [], []
    for cond in ("Dense_Base", "Dense_Rerank", "SkillSight_Base", "SkillSight_Rerank"):
        for h, a in zip(hit3_mat[cond], acc_mat[cond]):
            (hit_accs if h > 0.5 else miss_accs).append(a)
    acc_hit = float(np.mean(hit_accs)) if hit_accs else 0.0
    acc_miss = float(np.mean(miss_accs)) if miss_accs else 0.0

    # Specifically rescued queries: Base missed Gold@3 -> Rerank hit Gold@3
    rescued_d = (hit3_mat["Dense_Base"] < 0.5) & (hit3_mat["Dense_Rerank"] > 0.5)
    rescued_s = (hit3_mat["SkillSight_Base"] < 0.5) & (hit3_mat["SkillSight_Rerank"] > 0.5)

    md = [
        "# P6-1：端到端下游智能体任务执行验证（离线检索重排 → 在线任务准确率）",
        "",
        f"- **评测样本**：严格未见集 `Unseen-4,277` 中分层随机抽取 **200 条**（`medcalcbench` / `logicbench` / `theoremqa` / `champ` 各 50 条，固定随机种子 2026，全自动确定性判分，零人工/LLM 裁判偏差）。",
        "- **执行智能体**：统一使用 `glm-5.3-flash`（`temperature=0.0`），仅改变注入上下文的 Top-3 检索技能。",
        "",
        "## 1. 五条件端到端总表（200 条严格未见查询）",
        "",
        "| 条件 | 检索 R@3 | 下游任务准确率 Acc | ΔAcc vs Zero-Skill | ΔAcc vs 对应 Base | medcalc | logic | theorem | champ |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        vs_b = f"**{r['dAcc_vs_Base']:+.4f} ({r['sig_vs_Base']})**" if pd.notna(r.get("dAcc_vs_Base")) else "-"
        vs_0 = f"{r['dAcc_vs_Zero']:+.4f} ({r['sig_vs_Zero']})" if r["condition"] != "Zero_Skill" else "-"
        md.append(
            f"| `{r['condition']}` | {r['Ret_R@3']:.4f} | **{r['Agent_Acc']:.4f}** | {vs_0} | {vs_b} | "
            f"{r['Acc_medcalcbench']:.2f} | {r['Acc_logicbench']:.2f} | {r['Acc_theoremqa']:.2f} | {r['Acc_champ']:.2f} |"
        )

    md += [
        "",
        "## 2. 检索召回与下游准确率的因果归因",
        "",
        f"- **条件准确率（全部 800 次带技能执行）**：Top-3 命中 Gold 技能时 Agent 准确率 = **`{acc_hit:.1%}`**（n={len(hit_accs)}），未命中 Gold 技能时 = **`{acc_miss:.1%}`**（n={len(miss_accs)}），条件差距达 **`+{(acc_hit-acc_miss)*100:.1f}pp`**。",
        f"- **Dense 救回子集**（Base Top-3 未命中 → Rerank 成功拉入 Top-3，n={int(rescued_d.sum())}）：Agent 准确率由 **`{acc_mat['Dense_Base'][rescued_d].mean():.1%}`** 跃升至 **`{acc_mat['Dense_Rerank'][rescued_d].mean():.1%}`**（`+{(acc_mat['Dense_Rerank'][rescued_d].mean()-acc_mat['Dense_Base'][rescued_d].mean())*100:.1f}pp`）！",
        f"- **SkillSight 救回子集**（Base Top-3 未命中 → Rerank 成功拉入 Top-3，n={int(rescued_s.sum())}）：Agent 准确率由 **`{acc_mat['SkillSight_Base'][rescued_s].mean():.1%}`** 跃升至 **`{acc_mat['SkillSight_Rerank'][rescued_s].mean():.1%}`**（`+{(acc_mat['SkillSight_Rerank'][rescued_s].mean()-acc_mat['SkillSight_Base'][rescued_s].mean())*100:.1f}pp`）！",
    ]
    out_md = AUD / "e2e_agent_eval_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
