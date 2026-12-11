#!/usr/bin/env python
"""P1-1c: Cross-Agent Backbone E2E Verification using `deepseek-v4.1-flash`
on a stratified 80-query subset of the exact same 200 unseen E2E queries
(20 per task x 4 tasks: medcalcbench, logicbench, theoremqa, champ) across
5 key conditions:
  - Zero_Skill
  - Dense_Base
  - Dense_Rerank
  - SkillSight_Rerank_AdaptK
  - Oracle_Gold
Uses max_tokens=3000 to avoid reasoning truncation on deepseek-v4.1-flash.
"""
from __future__ import annotations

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
import requests
from scipy.stats import binomtest

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL = BASE / "标注"
SR = Path(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight"
    r"\复现实验\SkillSight复现\third_party\SR-Agents-main"
)
sys.path.insert(0, str(AUD))

from e2e_agent_eval import E2E_TASKS, build_agent_prompt, grade_answer, load_eval_data
from rerank import load_corpus, load_instances
from val_query_profile_o1 import TOKEN_RE, score_profile_match
import re


def call_deepseek_agent(cfg: dict, sys_p: str, usr_p: str) -> str:
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['_resolved_key']}", "Content-Type": "application/json"}
    headers.update(cfg.get("headers") or {})
    payload = {
        "model": cfg["model"],
        "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        "temperature": 0.0,
        "max_tokens": 3000,
    }
    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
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


def mcnemar_p(a: np.ndarray, b: np.ndarray) -> Tuple[float, int, int]:
    w = int(((a == 1) & (b == 0)).sum())
    l = int(((a == 0) & (b == 1)).sum())
    if w + l == 0:
        return 1.0, w, l
    return float(binomtest(min(w, l), n=w + l, p=0.5, alternative="two-sided").pvalue), w, l


def main() -> None:
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}
    gold_skills, qtext = load_instances(SR)
    eval_meta = load_eval_data()
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)

    with gzip.open(AUD / "ce_distill_pkg" / "ce_distill_data.json.gz", "rt", encoding="utf-8") as fh:
        unseen_set = set(json.load(fh)["eval_unseen_qids"])

    sc_npz = np.load(AUD / "ce_distill_pkg" / "ce_bge_base_unseen4200_scores.npz", allow_pickle=True)
    dist_map = {(str(q), int(si)): float(d) for q, si, d in zip(sc_npz["qids"], sc_npz["sis"], sc_npz["dist_scores"])}
    prof_map = {}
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

    # Exact first 20/task from the 200 E2E queries (80 total)
    rng = np.random.default_rng(2026)
    sample_qids: List[str] = []
    for tk in E2E_TASKS:
        pool = sorted([q for q, t in zip(all_qids, all_tasks) if t == tk and q in unseen_set and q in eval_meta])
        chosen50 = sorted(rng.choice(pool, size=min(50, len(pool)), replace=False).tolist())
        sample_qids.extend(chosen50[:20])

    cond_skills: Dict[Tuple[str, str], List[int]] = {}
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
            t20 = ord_f[:20]
            ce_v = np.array([dist_map.get((qid, int(idx_r[int(c)])), 0.0) for c in t20], dtype=np.float32)
            clo, chi = float(ce_v.min()), float(ce_v.max())
            ce_norm[t20] = (ce_v - clo) / (chi - clo) if chi - clo > 1e-8 else 0.5

            s_hyb = s_fam + 0.5 * p_norm + 0.5 * ce_norm
            ord_h = np.argsort(-s_hyb)
            top3_base = [int(idx_r[int(c)]) for c in np.argsort(-raw_r)[:3]]
            top3_rer = [int(idx_r[int(c)]) for c in ord_h[:3]]
            if rname == "Dense":
                cond_skills[(qid, "Dense_Base")] = top3_base
                cond_skills[(qid, "Dense_Rerank")] = top3_rer
            else:
                s_sorted = s_hyb[ord_h[:10]]
                rel_gap = float(s_sorted[0] - s_sorted[1]) / max(float(s_sorted[0] - s_sorted[-1]), 1e-6)
                cond_skills[(qid, "SkillSight_Rerank_AdaptK")] = top3_rer[:1] if rel_gap >= 0.25 else top3_rer

    for qid in sample_qids:
        cond_skills[(qid, "Zero_Skill")] = []
        cond_skills[(qid, "Oracle_Gold")] = [sid2idx[s] for s in sorted(gold_skills[qid]) if s in sid2idx][:3]

    conds = ["Zero_Skill", "Dense_Base", "Dense_Rerank", "SkillSight_Rerank_AdaptK", "Oracle_Gold"]
    out_path = AUD / "p11c_e2e_runs_deepseek41flash.jsonl"
    cache: Dict[Tuple[str, str], str] = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok"):
                    cache[(str(o["qid"]), str(o["cond"]))] = str(o["pred"])

    todo = [(q, c) for q in sample_qids for c in conds if (q, c) not in cache]
    print(f"[P1-1c DeepSeek-V4.1-Flash E2E] total={len(sample_qids)*len(conds)}, cached={len(cache)}, todo={len(todo)}", flush=True)
    if todo:
        cfg_all = json.loads((BASE / "llm" / "providers.json").read_text(encoding="utf-8"))
        cfg = dict(cfg_all.get("deepseek") or cfg_all["glm"])
        cfg["model"] = "deepseek-v4.1-flash"
        cfg["_resolved_key"] = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
        lock = threading.Lock()
        ok_c, err_c = 0, 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=12) as ex, out_path.open("a", encoding="utf-8") as fh:
            futs = {}
            for qid, cond in todo:
                tk = str(all_tasks[qid2r[qid]])
                sk_objs = [corpus[si] for si in cond_skills[(qid, cond)]]
                sp, up = build_agent_prompt(tk, qtext[qid], sk_objs, eval_meta[qid])
                futs[ex.submit(call_deepseek_agent, cfg, sp, up)] = (qid, cond)
            for fut in as_completed(futs):
                qid, cond = futs[fut]
                try:
                    pred = fut.result()
                    with lock:
                        fh.write(json.dumps({"qid": qid, "cond": cond, "ok": True, "pred": pred}, ensure_ascii=False) + "\n")
                        fh.flush()
                        cache[(qid, cond)] = pred
                        ok_c += 1
                        if ok_c % 50 == 0 or ok_c == len(todo):
                            print(f"  progress: {ok_c}/{len(todo)} ok, {err_c} err ({time.time()-t0:.1f}s)", flush=True)
                except Exception as exc:
                    with lock:
                        err_c += 1
                        if err_c <= 5:
                            print(f"  ERR {qid}/{cond}: {exc}", flush=True)

    tasks_s = np.array([str(all_tasks[qid2r[q]]) for q in sample_qids])
    acc_mat = {}
    rows = []
    for cond in conds:
        arr = np.array([grade_answer(str(tasks_s[i]), cache.get((q, cond), ""), eval_meta[q]) for i, q in enumerate(sample_qids)], dtype=np.int32)
        acc_mat[cond] = arr
        pm, w, l = mcnemar_p(arr, acc_mat["Zero_Skill"])
        row = {
            "condition": cond, "Agent_Acc": float(arr.mean()),
            "dAcc_vs_Zero": float(arr.mean() - acc_mat["Zero_Skill"].mean()),
            "win_loss": f"+{w}/-{l}", "mcnemar_p": pm,
        }
        for tk in E2E_TASKS:
            row[f"Acc_{tk}"] = float(arr[tasks_s == tk].mean())
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(AUD / "p11c_e2e_deepseek_summary.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P1-1c：跨智能体模型泛化验证（`deepseek-v4.1-flash`, n = 80 严格未见分层子集）",
        "",
        "| 条件 | **Agent 准确率** | Δ vs Zero | 胜/负 | McNemar p | medcalc | logic | theorem | champ |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        md.append(
            f"| `{r['condition']}` | **{r['Agent_Acc']:.1%}** | {r['dAcc_vs_Zero']*100:+.1f}pp | "
            f"{r['win_loss']} | {r['mcnemar_p']:.4f} | "
            f"{r['Acc_medcalcbench']:.1%} | {r['Acc_logicbench']:.1%} | {r['Acc_theoremqa']:.1%} | {r['Acc_champ']:.1%} |"
        )
    out_md = AUD / "p11c_e2e_deepseek_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
