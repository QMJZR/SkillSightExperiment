#!/usr/bin/env python
"""P1-1b: End-to-End Downstream Code Execution Verification on BigCodeBench
(the #1 FM-concentrated task at 48.6%!) using REAL Python `unittest` Sandbox Execution.

Selects 50 strictly unseen, gold-verified executable BigCodeBench queries from
Unseen-4,277 (fixed seed=2026; reference gold solution verified to pass unittest
locally with MPLBACKEND=Agg, eliminating missing-package/GUI artifacts).
Evaluates 6 conditions using `glm-5.3-flash` (temp=0.0):
  - Zero_Skill, Dense_Base, Dense_Rerank, SkillSight_Base, SkillSight_Rerank, Oracle_Gold
and grades Pass@1 by executing each generated function against the official
BigCodeBench `unittest` suite in an isolated temp directory (12s timeout).
"""
from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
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

from rerank import load_corpus, load_instances
from val_query_profile_o1 import TOKEN_RE, score_profile_match


def run_unittest(code_prompt: str, solution_code: str, test_code: str, timeout: int = 12) -> Tuple[int, str]:
    """Execute generated code + official BigCodeBench unittest in isolated temp dir."""
    # If solution already contains `def task_func`, use it directly (prepend imports from code_prompt if missing)
    if re.search(r"\bdef\s+task_func\s*\(", solution_code):
        full_src = code_prompt.split("def task_func")[0] + "\n" + solution_code + "\n\n" + test_code + "\n\nif __name__ == '__main__':\n    unittest.main()\n"
    else:
        # Indented body completion
        lines = solution_code.splitlines()
        if lines and not lines[0].startswith((" ", "\t")):
            solution_code = "\n".join("    " + ln for ln in lines)
        full_src = code_prompt + "\n" + solution_code + "\n\n" + test_code + "\n\nif __name__ == '__main__':\n    unittest.main()\n"

    tdir = tempfile.mkdtemp(prefix="bcb_sb_")
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    try:
        fp = Path(tdir) / "test_run.py"
        fp.write_text(full_src, encoding="utf-8")
        r = subprocess.run(
            [sys.executable, str(fp)],
            cwd=tdir,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        if r.returncode == 0:
            return 1, "OK"
        err = (r.stderr or r.stdout or "").strip().splitlines()
        return 0, (err[-1][:120] if err else f"rc={r.returncode}")
    except subprocess.TimeoutExpired:
        return 0, "TIMEOUT"
    except Exception as e:
        return 0, str(e)[:120]
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def extract_python_code(txt: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, re.S)
    if m:
        return max(m, key=len).strip()
    return txt.strip()


def call_code_agent(cfg: dict, question: str, code_prompt: str, skills: List[dict]) -> str:
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['_resolved_key']}", "Content-Type": "application/json"}
    headers.update(cfg.get("headers") or {})

    if not skills:
        sk_block = "No external skills provided. Write the function directly."
    else:
        parts = []
        for i, s in enumerate(skills, 1):
            parts.append(
                f"### Skill {i}: {s.get('name', s.get('skill_id', ''))}\n"
                f"Description: {str(s.get('description', ''))[:300]}\n"
                f"Content:\n{str(s.get('content', ''))[:1600]}"
            )
        sk_block = "\n\n".join(parts)

    sys_p = (
        "You are an expert Python coding agent. Given a programming task, a starter code signature, "
        "and optional retrieved reference skills, write the complete, self-contained Python implementation "
        "including all necessary imports and `def task_func(...)`. "
        "Use exact APIs and conventions from relevant skills; ignore irrelevant skills. "
        "Return ONLY a single ```python ... ``` code block, no explanations."
    )
    usr_p = (
        f"=== RETRIEVED SKILLS ===\n{sk_block}\n\n"
        f"=== TASK DESCRIPTION ===\n{question[:3200]}\n\n"
        f"=== STARTER CODE ===\n```python\n{code_prompt}\n```"
    )
    payload = {
        "model": cfg["model"],
        "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        "temperature": 0.0,
        "max_tokens": 1600,
    }
    for attempt in range(3):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=90)
            r.raise_for_status()
            txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
            if not txt:
                raise RuntimeError("Empty content")
            return extract_python_code(txt)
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
    print("[P1-1b BigCodeBench] Loading corpus & unseen BigCodeBench tasks...", flush=True)
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}
    gold_skills, qtext = load_instances(SR)
    bc_items = {
        str(o["instance_id"]): o["eval_data"]
        for o in json.loads((SR / "data" / "bench" / "instances" / "bigcodebench.json").read_text(encoding="utf-8"))
    }

    with gzip.open(AUD / "ce_distill_pkg" / "ce_distill_data.json.gz", "rt", encoding="utf-8") as fh:
        unseen_set = set(json.load(fh)["eval_unseen_qids"])

    # Step 1: Select 50 gold-verified executable unseen BigCodeBench queries (cached)
    sel_cache = AUD / "p11b_bigcodebench50_verified_qids.json"
    if sel_cache.exists():
        sample_qids = json.loads(sel_cache.read_text(encoding="utf-8"))
    else:
        pool = sorted([q for q in bc_items if q in unseen_set])
        rng = np.random.default_rng(2026)
        perm = rng.permutation(len(pool))
        sample_qids = []
        tested = 0
        for idx_i in perm:
            q = pool[int(idx_i)]
            ed = bc_items[q]
            tested += 1
            passed, _ = run_unittest(ed["code_prompt"], ed["answer"], ed["test"], timeout=10)
            if passed:
                sample_qids.append(q)
                if len(sample_qids) % 10 == 0:
                    print(f"  gold-verified {len(sample_qids)}/50 (tested {tested})", flush=True)
                if len(sample_qids) >= 50:
                    break
        sample_qids = sorted(sample_qids)
        sel_cache.write_text(json.dumps(sample_qids, indent=2), encoding="utf-8")
        print(f"  Verified 50 executable unseen BigCodeBench tasks out of {tested} tested!", flush=True)

    # Step 2: Prepare Top-3 skills for all 6 conditions (using metadata-free fam_pred_soft!)
    oof_sfam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    oof_q_probs = np.load(AUD / "_oof_pred_query_probs_5fold.npy")
    q_classes = np.load(AUD / "_oof_pred_query_classes.npy", allow_pickle=True).astype(str).tolist()
    sfam_to_6 = {c: i for i, c in enumerate(q_classes)}
    oof_s6 = np.array([sfam_to_6.get(f, -1) for f in oof_sfam], dtype=np.int32)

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
    qid2r = {str(q): i for i, q in enumerate(d_den["query_ids"])}

    cond_skills: Dict[Tuple[str, str], List[int]] = {}
    for rname, d_npz, wf in [("Dense", d_den, 1.0), ("SkillSight", d_ss, 2.0)]:
        for qid in sample_qids:
            r = qid2r[qid]
            idx_r = d_npz["indices"][r].astype(np.int32)
            raw_r = d_npz["scores"][r].astype(np.float32)
            lo, hi = float(raw_r.min()), float(raw_r.max())
            s_base = (raw_r - lo) / (hi - lo) if hi - lo > 1e-8 else np.full_like(raw_r, 0.5)

            cand_s6 = oof_s6[idx_r]
            fam_soft = np.zeros_like(s_base)
            vm = cand_s6 >= 0
            fam_soft[vm] = oof_q_probs[r, cand_s6[vm]]
            s_fam = s_base + wf * fam_soft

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
            cond_skills[(qid, f"{rname}_Base")] = [int(idx_r[int(c)]) for c in np.argsort(-raw_r)[:3]]
            cond_skills[(qid, f"{rname}_Rerank")] = [int(idx_r[int(c)]) for c in np.argsort(-s_hyb)[:3]]

    for qid in sample_qids:
        cond_skills[(qid, "Zero_Skill")] = []
        cond_skills[(qid, "Oracle_Gold")] = [sid2idx[s] for s in sorted(gold_skills[qid]) if s in sid2idx][:3]

    conds = ["Zero_Skill", "Dense_Base", "Dense_Rerank", "SkillSight_Base", "SkillSight_Rerank", "Oracle_Gold"]

    # Step 3: Run LLM code generation (resumable cache)
    out_jsonl = AUD / "p11b_bigcodebench50_runs_glm53flash.jsonl"
    cache: Dict[Tuple[str, str], dict] = {}
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok"):
                    cache[(str(o["qid"]), str(o["cond"]))] = o

    todo = [(q, c) for q in sample_qids for c in conds if (q, c) not in cache]
    print(f"[P1-1b] Code-gen runs: total={len(sample_qids)*len(conds)}, cached={len(cache)}, todo={len(todo)}", flush=True)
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
        with ThreadPoolExecutor(max_workers=12) as ex, out_jsonl.open("a", encoding="utf-8") as fh:
            futs = {}
            for qid, cond in todo:
                sk_objs = [corpus[si] for si in cond_skills[(qid, cond)]]
                futs[ex.submit(call_code_agent, cfg, qtext[qid], bc_items[qid]["code_prompt"], sk_objs)] = (qid, cond)
            for fut in as_completed(futs):
                qid, cond = futs[fut]
                try:
                    code = fut.result()
                    passed, msg = run_unittest(bc_items[qid]["code_prompt"], code, bc_items[qid]["test"], timeout=12)
                    rec = {"qid": qid, "cond": cond, "ok": True, "passed": passed, "msg": msg, "code": code}
                    with lock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        cache[(qid, cond)] = rec
                        ok_c += 1
                        if ok_c % 50 == 0 or ok_c == len(todo):
                            print(f"  progress: {ok_c}/{len(todo)} ok, {err_c} err ({time.time()-t0:.1f}s)", flush=True)
                except Exception as exc:
                    with lock:
                        err_c += 1
                        if err_c <= 5:
                            print(f"  ERR {qid}/{cond}: {exc}", flush=True)

    # Step 4: Aggregate Pass@1 & McNemar tests
    pass_mat = {}
    rows = []
    for cond in conds:
        arr = np.array([int(cache.get((q, cond), {}).get("passed", 0)) for q in sample_qids], dtype=np.int32)
        r3s = []
        for q in sample_qids:
            gset = gold_skills[q]
            inj = {skill_ids[si] for si in cond_skills[(q, cond)]}
            r3s.append(len(gset & inj) / len(gset) if gset else 0.0)
        pass_mat[cond] = arr
        pm, w, l = mcnemar_p(arr, pass_mat["Zero_Skill"])
        rows.append({
            "condition": cond,
            "Ret_R@3": float(np.mean(r3s)),
            "Pass@1": float(arr.mean()),
            "n_pass": int(arr.sum()),
            "dPass_vs_Zero": float(arr.mean() - pass_mat["Zero_Skill"].mean()),
            "win_loss_vs_Zero": f"+{w}/-{l}",
            "mcnemar_p_vs_Zero": pm,
        })

    df = pd.DataFrame(rows)
    df.to_csv(AUD / "p11b_bigcodebench50_summary.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P1-1b：BigCodeBench 真实 Python 单元测试沙箱端到端执行验证（n = 50 严格未见）",
        "",
        "> 针对 FM 最集中任务 `bigcodebench`（48.6%），从 `Unseen-4,277` 中随机筛选 50 条参考答案本地单元测试 100% 通过的题目，以 `glm-5.3-flash`（`temp=0.0`）在 6 条件下生成可执行代码并在隔离沙箱中跑官方 `unittest`（12s 超时）。",
        "",
        "| 条件 | 检索 R@3 | **单元测试 Pass@1 (pass/50)** | Δ vs Zero | 胜/负 | McNemar p |",
        "|---|---:|---|---:|---|---:|",
    ]
    for _, r in df.iterrows():
        md.append(
            f"| `{r['condition']}` | {r['Ret_R@3']:.3f} | **{r['Pass@1']:.1%}** ({int(r['n_pass'])}/50) | "
            f"{r['dPass_vs_Zero']*100:+.1f}pp | {r['win_loss_vs_Zero']} | {r['mcnemar_p_vs_Zero']:.4f} |"
        )
    out_md = AUD / "p11b_bigcodebench50_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
