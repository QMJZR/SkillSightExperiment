#!/usr/bin/env python
"""P2-1: O(1) Query-Side Functional Requirement Profile Expansion (1 LLM call per query)
across ALL 6 SRA-Bench tasks, with Head+Tail truncation to preserve tail task instructions
in long clinical notes (e.g., MedCalcBench median 3,262 chars).

Compares O(1) Query-Side Functional Profile (1 call/query, millisecond matching) directly
against O(K) Pairwise LLM Slot Scoring (15 calls/query) on both Dense and SkillSight.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

from rerank import TASKS, load_corpus, load_instances, minmax_per_row

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL = BASE / "标注"
SR = Path(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight\复现实验\SkillSight复现\third_party\SR-Agents-main"
)

SYSTEM_PROMPT = (
    "You are an expert functional requirement analyzer for LLM agent skill retrieval.\n"
    "Given a user task query (which may be a Python coding problem, math/logic problem, "
    "clinical medical calculation, or database/tool query), extract the SPECIFIC executable "
    "functional requirements a matching skill MUST provide.\n"
    'Return ONLY a compact JSON object with 3 keys:\n'
    '{\n'
    '  "methods_or_apis": ["exact formula/calculator/theorem/logical rule/Python function names (2-8 items)"],\n'
    '  "data_source_or_domain": ["exact table/database/corpus/library/clinical entity (1-4 items)"],\n'
    '  "key_terms": ["distinctive technical terms required by the solution (3-8 items)"]\n'
    '}\n'
    "Rules:\n"
    "- Focus on the EXACT named method/formula/API/table requested (especially check the end of long queries!).\n"
    "- Output lowercase concise phrases/names. No markdown fences or explanation."
)

TOKEN_RE = re.compile(r"[a-z0-9_]+")


def head_tail_truncate(text: str, head: int = 600, tail: int = 1200) -> str:
    if len(text) <= head + tail + 40:
        return text
    return text[:head] + "\n...[middle omitted]...\n" + text[-tail:]


def call_profile_llm(cfg: dict, query: str) -> dict:
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['_resolved_key']}", "Content-Type": "application/json"}
    headers.update(cfg.get("headers") or {})
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": head_tail_truncate(query)},
        ],
        "temperature": 0.0,
        "max_tokens": 350,
    }
    if cfg.get("extra_body"):
        payload.update(cfg["extra_body"])

    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            txt = (resp.json()["choices"][0]["message"].get("content") or "").strip()
            txt = re.sub(r"^```(?:json)?\s*", "", txt)
            txt = re.sub(r"\s*```$", "", txt)
            s, e = txt.find("{"), txt.rfind("}")
            obj = json.loads(txt[s : e + 1])
            return {
                "methods_or_apis": [str(x).strip().lower() for x in obj.get("methods_or_apis", []) if str(x).strip()],
                "data_source_or_domain": [str(x).strip().lower() for x in obj.get("data_source_or_domain", []) if str(x).strip()],
                "key_terms": [str(x).strip().lower() for x in obj.get("key_terms", []) if str(x).strip()],
            }
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError("unreachable")


def paired_bootstrap_p(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Tuple[float, str]:
    diff = (a - b).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bm = diff[idx].mean(axis=1)
    p = min(1.0, 2.0 * min(float(np.mean(bm <= 0.0)), float(np.mean(bm >= 0.0))))
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    return p, sig


def score_profile_match(profile: dict, skill_head: str, skill_full: str, skill_toks: Set[str]) -> float:
    """Fast millisecond functional profile match score in [0, 1]."""
    def phrase_hit(phrase: str, head: str, full: str, toks: Set[str]) -> float:
        p = phrase.strip().lower()
        if not p:
            return 0.0
        # Exact phrase hit in title/description gets full 1.0; in body gets 0.8
        if p in head:
            return 1.0
        if p in full:
            return 0.8
        # Fallback: token coverage for multi-word phrases
        ptoks = [t for t in TOKEN_RE.findall(p) if len(t) > 1]
        if not ptoks:
            return 0.0
        return 0.65 * (sum(1 for t in ptoks if t in toks) / len(ptoks))

    m_list = profile.get("methods_or_apis", [])
    d_list = profile.get("data_source_or_domain", [])
    k_list = profile.get("key_terms", [])

    s_m = float(np.mean([phrase_hit(x, skill_head, skill_full, skill_toks) for x in m_list])) if m_list else 0.0
    s_d = float(np.mean([phrase_hit(x, skill_head, skill_full, skill_toks) for x in d_list])) if d_list else 0.0
    s_k = float(np.mean([phrase_hit(x, skill_head, skill_full, skill_toks) for x in k_list])) if k_list else 0.0
    return 0.55 * s_m + 0.25 * s_d + 0.20 * s_k


def per_query_metrics(sc_mat, idx, skill_ids, qids, gold):
    order = np.argsort(-sc_mat, axis=1)[:, :10]
    n = len(qids)
    r1, r5, r10, mrr, f10 = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for r in range(n):
        gs = gold.get(qids[r], set())
        if not gs:
            continue
        top = idx[r][order[r]]
        ng = len(gs)
        r1[r] = len(gs & {skill_ids[top[0]]}) / ng
        r5[r] = len(gs & {skill_ids[j] for j in top[:5]}) / ng
        r10[r] = len(gs & {skill_ids[j] for j in top[:10]}) / ng
        f10[r] = 0.0 if (gs & {skill_ids[j] for j in top[:10]}) else 1.0
        for rk, j in enumerate(top, 1):
            if skill_ids[j] in gs:
                mrr[r] = 1.0 / rk
                break
    return {"R@1": r1, "R@5": r5, "R@10": r10, "MRR@10": mrr, "fail@10": f10}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(BASE / "llm" / "providers.json"))
    ap.add_argument("--provider", default="glm")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-jsonl", default=str(AUD / "val200_query_profiles_glm53flash.jsonl"))
    args = ap.parse_args()

    print("[1/3] Loading corpus, instances, and validation 200 queries...")
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    gold, qtext = load_instances(SR)
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)

    ps = pd.read_csv(LBL / "pilot_sample.csv")
    ps["query_id"] = ps["query_id"].astype(str)
    val_qids = sorted(set(ps[ps["split"] == "validation"]["query_id"]))

    out_path = Path(args.out_jsonl)
    prof_map: Dict[str, dict] = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok"):
                    prof_map[str(o["query_id"])] = o["profile"]

    todo = [q for q in val_qids if q not in prof_map]
    print(f"[2/3] Query-side O(1) profiles: target={len(val_qids)}, cached={len(val_qids)-len(todo)}, todo={len(todo)}")
    if todo:
        cfg_all = json.loads(Path(args.config).read_text(encoding="utf-8"))
        cfg = dict(cfg_all[args.provider])
        cfg["model"] = args.model
        cfg["_resolved_key"] = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
        lock = threading.Lock()
        done_c, err_c = 0, 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex, out_path.open("a", encoding="utf-8") as fh:
            futs = {ex.submit(call_profile_llm, cfg, qtext[q]): q for q in todo}
            for fut in as_completed(futs):
                qid = futs[fut]
                try:
                    prof = fut.result()
                    with lock:
                        fh.write(json.dumps({"query_id": qid, "ok": True, "profile": prof}, ensure_ascii=False) + "\n")
                        fh.flush()
                        prof_map[qid] = prof
                        done_c += 1
                        if done_c % 50 == 0 or done_c == len(todo):
                            print(f"      progress: {done_c}/{len(todo)} ok, {err_c} err ({time.time()-t0:.1f}s)", flush=True)
                except Exception as exc:
                    with lock:
                        err_c += 1
                        print(f"      ERROR {qid}: {exc}", flush=True)

    print("[3/3] Matching O(1) profiles across Top-100 on Dense & SkillSight...")
    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]

    val_set = set(val_qids)
    md = [
        "# P2-1：跨 6 任务 O(1) Query 侧功能画像重排（Head+Tail 截断，1 次 LLM 调用/query）",
        "",
        "对比此前成对打分（`O(K)=15` 次 LLM 调用/query），本方法每条 query 仅需 **1 次** `glm-5.3-flash` 调用（**15× 加速**），并采用 Head(600)+Tail(1200) 截断完整保留 `medcalcbench` 长病历尾部的 `Task:` 指令。",
        "",
    ]

    all_rows = []
    for ret_name, npz_path in [("Dense", LBL / "dense_top100_8k.npz"), ("SkillSight", AUD / "skillsight_top100.npz")]:
        d = np.load(npz_path, allow_pickle=True)
        qids_all = [str(q) for q in d["query_ids"]]
        tasks_all = np.array([str(t) for t in d["tasks"]])
        vrows = np.array([i for i, q in enumerate(qids_all) if q in val_set], dtype=np.int32)
        qids = [qids_all[r] for r in vrows]
        tasks = tasks_all[vrows]
        idx = d["indices"][vrows].astype(np.int32)
        raw = d["scores"][vrows].astype(np.float32)
        norm = minmax_per_row(raw)
        fam = (oof_fam[idx] == tasks[:, None]).astype(np.float32)
        s_fam = norm + 1.0 * fam

        t_match = time.time()
        pmat = np.zeros_like(norm, dtype=np.float32)
        for r, qid in enumerate(qids):
            prof = prof_map.get(qid)
            if not prof:
                continue
            for c in range(idx.shape[1]):
                si = int(idx[r, c])
                pmat[r, c] = score_profile_match(prof, skill_heads[si], skill_fulls[si], skill_toks[si])
        pmat_norm = minmax_per_row(pmat)
        match_ms = (time.time() - t_match) * 1000.0 / len(qids)

        m_base = per_query_metrics(raw, idx, skill_ids, qids, gold)
        m_fam = per_query_metrics(s_fam, idx, skill_ids, qids, gold)

        md.append(f"## {ret_name} 基线（Validation 200，离线匹配仅 `{match_ms:.1f} ms/query`）")
        md.append("")
        md.append("| 变体 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs fam) | MRR@10 (Δ vs fam) | fail@10 |")
        md.append("|---|---|---|---|---|---:|")

        for cname, smat in [
            ("0_base", raw),
            ("1_family_oof", s_fam),
            ("2_fam+prof_raw(w=0.2)", s_fam + 0.2 * pmat),
            ("3_fam+prof_raw(w=0.5)", s_fam + 0.5 * pmat),
            ("4_fam+prof_raw(w=1.0)", s_fam + 1.0 * pmat),
            ("5_fam+prof_norm(w=0.2)", s_fam + 0.2 * pmat_norm),
            ("6_fam+prof_norm(w=0.5)", s_fam + 0.5 * pmat_norm),
        ]:
            m = per_query_metrics(smat, idx, skill_ids, qids, gold)
            p1, s1 = paired_bootstrap_p(m["R@1"], m_fam["R@1"]) if cname not in ("0_base", "1_family_oof") else (1.0, "")
            p5, s5 = paired_bootstrap_p(m["R@5"], m_fam["R@5"]) if cname not in ("0_base", "1_family_oof") else (1.0, "")
            p10, s10 = paired_bootstrap_p(m["R@10"], m_fam["R@10"]) if cname not in ("0_base", "1_family_oof") else (1.0, "")
            pm, sm = paired_bootstrap_p(m["MRR@10"], m_fam["MRR@10"]) if cname not in ("0_base", "1_family_oof") else (1.0, "")
            md.append(
                f"| `{cname}` | **{m['R@1'].mean():.4f}** ({m['R@1'].mean()-m_fam['R@1'].mean():+.4f} {s1}) | "
                f"**{m['R@5'].mean():.4f}** ({m['R@5'].mean()-m_fam['R@5'].mean():+.4f} {s5}) | "
                f"**{m['R@10'].mean():.4f}** ({m['R@10'].mean()-m_fam['R@10'].mean():+.4f} {s10}) | "
                f"**{m['MRR@10'].mean():.4f}** ({m['MRR@10'].mean()-m_fam['MRR@10'].mean():+.4f} {sm}) | "
                f"{m['fail@10'].mean():.1%} |"
            )
            all_rows.append({
                "retriever": ret_name, "variant": cname,
                "R@1": float(m["R@1"].mean()), "R@5": float(m["R@5"].mean()),
                "R@10": float(m["R@10"].mean()), "MRR@10": float(m["MRR@10"].mean()),
                "fail@10": float(m["fail@10"].mean()), "sig_R1": s1, "sig_R5": s5, "sig_R10": s10, "sig_MRR": sm,
            })

        # Per-task breakdown for 3_fam+prof_raw(w=0.5)
        m_best = per_query_metrics(s_fam + 0.5 * pmat, idx, skill_ids, qids, gold)
        md.append("")
        md.append(f"### {ret_name} 分任务对比（`1_family_oof` → `3_fam+prof_raw(w=0.5)`）")
        md.append("")
        md.append("| 任务 | n | R@1 | R@5 | R@10 | MRR@10 |")
        md.append("|---|---:|---|---|---|---|")
        for t in TASKS:
            mt = tasks == t
            md.append(
                f"| `{t}` | {int(mt.sum())} | {m_fam['R@1'][mt].mean():.3f} → **{m_best['R@1'][mt].mean():.3f}** | "
                f"{m_fam['R@5'][mt].mean():.3f} → **{m_best['R@5'][mt].mean():.3f}** | "
                f"{m_fam['R@10'][mt].mean():.3f} → **{m_best['R@10'][mt].mean():.3f}** | "
                f"{m_fam['MRR@10'][mt].mean():.3f} → **{m_best['MRR@10'][mt].mean():.3f}** |"
            )
        md.append("")

    pd.DataFrame(all_rows).to_csv(AUD / "val_query_profile_o1.csv", index=False, encoding="utf-8-sig")
    out_md = AUD / "val_query_profile_o1_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"\nSaved: {out_md}")


if __name__ == "__main__":
    main()
