#!/usr/bin/env python
"""P4-3 Part 2: Cross-LLM Model-Agnostic Ablation on Validation 200.

Generates O(1) Query-Side Functional Profiles on Validation 200 using a SECOND,
completely independent LLM (`deepseek-v4.1-flash`, max_tokens=4000) and compares
head-to-head against `glm-5.3-flash` on both Dense and SkillSight (R@1/R@5/R@10/MRR@10
+ 10,000-iteration paired bootstrap), proving our O(1) functional profile method is
not tied to a single proprietary model.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import requests

from rerank import load_corpus, load_instances, minmax_per_row
from val_query_profile_o1 import (
    AUD,
    BASE,
    LBL,
    SR,
    SYSTEM_PROMPT,
    TOKEN_RE,
    head_tail_truncate,
    paired_bootstrap_p,
    per_query_metrics,
    score_profile_match,
)


def call_profile_llm_flex(cfg: dict, query: str, max_tokens: int = 4000) -> dict:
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
        "max_tokens": max_tokens,
    }
    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            resp.raise_for_status()
            txt = (resp.json()["choices"][0]["message"].get("content") or "").strip()
            if not txt:
                raise RuntimeError("Empty content")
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
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def load_prof_map(path: Path) -> Dict[str, dict]:
    pm: Dict[str, dict] = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok") and isinstance(o.get("profile"), dict):
                    pm[str(o["query_id"])] = o["profile"]
    return pm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alt-model", default="deepseek-v4.1-flash")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-jsonl", default=str(AUD / "val200_query_profiles_deepseek41flash.jsonl"))
    args = ap.parse_args()

    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    gold, qtext = load_instances(SR)
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)

    ps = pd.read_csv(LBL / "pilot_sample.csv")
    ps["query_id"] = ps["query_id"].astype(str)
    val_qids = sorted(set(ps[ps["split"] == "validation"]["query_id"]))

    glm_map = load_prof_map(AUD / "val200_query_profiles_glm53flash.jsonl")
    out_path = Path(args.out_jsonl)
    alt_map = load_prof_map(out_path)

    todo = [q for q in val_qids if q not in alt_map]
    print(f"[1/2] Cross-LLM O(1) profiles ({args.alt_model}): total={len(val_qids)}, cached={len(val_qids)-len(todo)}, todo={len(todo)}", flush=True)
    if todo:
        cfg_all = json.loads((BASE / "llm" / "providers.json").read_text(encoding="utf-8"))
        cfg = dict(cfg_all["glm"])
        cfg["model"] = args.alt_model
        cfg["_resolved_key"] = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
        if not cfg["_resolved_key"]:
            raise RuntimeError("Missing OPENCODE_KEY")
        lock = threading.Lock()
        done_c, err_c = 0, 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex, out_path.open("a", encoding="utf-8") as fh:
            futs = {ex.submit(call_profile_llm_flex, cfg, qtext[q], 4000): q for q in todo}
            for fut in as_completed(futs):
                qid = futs[fut]
                try:
                    prof = fut.result()
                    with lock:
                        fh.write(json.dumps({"query_id": qid, "ok": True, "profile": prof, "model": args.alt_model}, ensure_ascii=False) + "\n")
                        fh.flush()
                        alt_map[qid] = prof
                        done_c += 1
                        if done_c % 40 == 0 or done_c == len(todo):
                            print(f"  progress: {done_c}/{len(todo)} ok, {err_c} err ({time.time()-t0:.1f}s)", flush=True)
                except Exception as exc:
                    with lock:
                        err_c += 1
                        if err_c <= 5:
                            print(f"  ERROR {qid}: {exc}", flush=True)
        print(f"  Done: {len(alt_map)}/{len(val_qids)}, errors={err_c}", flush=True)

    print("[2/2] Evaluating glm-5.3-flash vs deepseek-v4.1-flash on Validation 200...", flush=True)
    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]

    rows = []
    for ret_name, npz_path, wf in [
        ("Dense", LBL / "dense_top100_8k.npz", 1.0),
        ("SkillSight", AUD / "skillsight_top100.npz", 2.0),
    ]:
        d = np.load(npz_path, allow_pickle=True)
        all_qids = [str(q) for q in d["query_ids"]]
        qid2r = {q: i for i, q in enumerate(all_qids)}
        vrows = np.array([qid2r[q] for q in val_qids], dtype=np.int32)
        idx = d["indices"][vrows].astype(np.int32)
        raw = d["scores"][vrows].astype(np.float32)
        tasks = np.array([str(t) for t in d["tasks"]])[vrows]

        s_base = minmax_per_row(raw)
        fam_oof = (oof_fam[idx] == tasks[:, None]).astype(np.float32)
        s_fam = s_base + wf * fam_oof
        m_fam = per_query_metrics(s_fam, idx, skill_ids, val_qids, gold)

        rows.append({
            "retriever": ret_name, "profile_llm": "none (family_oof)", "cov": 200,
            "R@1": float(m_fam["R@1"].mean()), "R@5": float(m_fam["R@5"].mean()),
            "R@10": float(m_fam["R@10"].mean()), "MRR@10": float(m_fam["MRR@10"].mean()),
            "fail@10": float(m_fam["fail@10"].mean()),
            "dR1": 0.0, "sig_R1": "", "dR5": 0.0, "sig_R5": "", "dR10": 0.0, "sig_R10": "",
        })

        for mname, pmap in [("glm-5.3-flash", glm_map), (args.alt_model, alt_map)]:
            pmat = np.zeros_like(s_base, dtype=np.float32)
            for r, qid in enumerate(val_qids):
                prof = pmap.get(qid)
                if not prof:
                    continue
                for c in range(idx.shape[1]):
                    si = int(idx[r, c])
                    pmat[r, c] = score_profile_match(prof, skill_heads[si], skill_fulls[si], skill_toks[si])
            s_o1 = s_fam + 0.5 * minmax_per_row(pmat)
            m_o1 = per_query_metrics(s_o1, idx, skill_ids, val_qids, gold)
            _, sg1 = paired_bootstrap_p(m_o1["R@1"], m_fam["R@1"])
            _, sg5 = paired_bootstrap_p(m_o1["R@5"], m_fam["R@5"])
            _, sg10 = paired_bootstrap_p(m_o1["R@10"], m_fam["R@10"])
            rows.append({
                "retriever": ret_name, "profile_llm": mname, "cov": sum(1 for q in val_qids if q in pmap),
                "R@1": float(m_o1["R@1"].mean()), "R@5": float(m_o1["R@5"].mean()),
                "R@10": float(m_o1["R@10"].mean()), "MRR@10": float(m_o1["MRR@10"].mean()),
                "fail@10": float(m_o1["fail@10"].mean()),
                "dR1": float((m_o1["R@1"] - m_fam["R@1"]).mean()), "sig_R1": sg1,
                "dR5": float((m_o1["R@5"] - m_fam["R@5"]).mean()), "sig_R5": sg5,
                "dR10": float((m_o1["R@10"] - m_fam["R@10"]).mean()), "sig_R10": sg10,
            })

    df = pd.DataFrame(rows)
    df.to_csv(AUD / "val_o1_cross_llm_ablation.csv", index=False, encoding="utf-8-sig")
    md = [
        "# P4-3（下）：跨 LLM 模型无关性消融（Validation 200，`glm-5.3-flash` vs `deepseek-v4.1-flash`）",
        "",
        "| 底座检索器 | $O(1)$ 画像生成模型 | 覆盖 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs fam) | MRR@10 | fail@10 |",
        "|---|---|---:|---|---|---|---:|---:|",
    ]
    for _, r in df.iterrows():
        if r["profile_llm"].startswith("none"):
            md.append(f"| `{r['retriever']}` | `{r['profile_llm']}` | {int(r['cov'])} | {r['R@1']:.4f} | {r['R@5']:.4f} | {r['R@10']:.4f} | {r['MRR@10']:.4f} | {r['fail@10']:.1%} |")
        else:
            md.append(
                f"| `{r['retriever']}` | **`{r['profile_llm']}`** | {int(r['cov'])} | "
                f"**{r['R@1']:.4f}** ({r['dR1']:+.4f} {r['sig_R1']}) | "
                f"**{r['R@5']:.4f}** ({r['dR5']:+.4f} {r['sig_R5']}) | "
                f"**{r['R@10']:.4f}** ({r['dR10']:+.4f} {r['sig_R10']}) | {r['MRR@10']:.4f} | {r['fail@10']:.1%} |"
            )
    out_md = AUD / "val_o1_cross_llm_ablation.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}", flush=True)


if __name__ == "__main__":
    main()
