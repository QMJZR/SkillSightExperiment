#!/usr/bin/env python
"""P2-3: Strictly Unseen Holdout Validation (600 stratified queries = 100 per task,
zero overlap with Validation 200) for our O(1) Query-Side Functional Profile Reranker.

Fixes hyperparameter w=0.5 (selected on Validation 200) and evaluates generalization on
600 unseen holdout queries across both Dense and SkillSight with 10,000-iteration
paired bootstrap significance tests.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from rerank import TASKS, load_corpus, load_instances, minmax_per_row
from val_query_profile_o1 import (
    AUD,
    BASE,
    LBL,
    SR,
    TOKEN_RE,
    call_profile_llm,
    paired_bootstrap_p,
    per_query_metrics,
    score_profile_match,
)


def main() -> None:
    print("[1/3] Selecting 600 strictly unseen stratified Holdout queries (100/task)...")
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    gold, qtext = load_instances(SR)
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)

    ps = pd.read_csv(LBL / "pilot_sample.csv")
    ps["query_id"] = ps["query_id"].astype(str)
    val_set = set(ps[ps["split"] == "validation"]["query_id"])

    d_ref = np.load(LBL / "dense_top100_8k.npz", allow_pickle=True)
    qids_ref = [str(q) for q in d_ref["query_ids"]]
    tasks_ref = np.array([str(t) for t in d_ref["tasks"]])

    rng = np.random.default_rng(2026)
    holdout_qids: List[str] = []
    for t in TASKS:
        cands = [qids_ref[i] for i in np.where(tasks_ref == t)[0] if qids_ref[i] not in val_set]
        sel = sorted(rng.choice(cands, size=min(100, len(cands)), replace=False).tolist())
        holdout_qids.extend(sel)
    holdout_set = set(holdout_qids)
    assert len(holdout_set & val_set) == 0

    out_path = AUD / "holdout600_query_profiles_glm53flash.jsonl"
    prof_map: Dict[str, dict] = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok"):
                    prof_map[str(o["query_id"])] = o["profile"]

    todo = [q for q in holdout_qids if q not in prof_map]
    print(f"[2/3] Holdout-600 O(1) profiles: target={len(holdout_qids)}, cached={len(holdout_qids)-len(todo)}, todo={len(todo)}")
    if todo:
        cfg_all = json.loads((BASE / "llm" / "providers.json").read_text(encoding="utf-8"))
        cfg = dict(cfg_all["glm"])
        cfg["model"] = "glm-5.3-flash"
        cfg["_resolved_key"] = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
        lock = threading.Lock()
        done_c, err_c = 0, 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=12) as ex, out_path.open("a", encoding="utf-8") as fh:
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
                        if done_c % 100 == 0 or done_c == len(todo):
                            print(f"      progress: {done_c}/{len(todo)} ok, {err_c} err ({time.time()-t0:.1f}s)", flush=True)
                except Exception:
                    with lock:
                        err_c += 1

    print("[3/3] Evaluating frozen w=0.5 on 600 strictly unseen Holdout queries (Dense & SkillSight)...")
    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]

    md = [
        "# P2-3：严格未见 Holdout（600 条，每任务 100 条）O(1) Query 侧功能画像泛化评测",
        "",
        "- 零调参泄漏：固定采用 Validation 200 上选定的 `prof_norm (w=0.5)` 与 `prof_raw (w=1.0)`，在 600 条严格未见样本上验证泛化性。",
        "",
    ]
    rows_out = []
    for ret_name, npz_path in [("Dense", LBL / "dense_top100_8k.npz"), ("SkillSight", AUD / "skillsight_top100.npz")]:
        d = np.load(npz_path, allow_pickle=True)
        qids_all = [str(q) for q in d["query_ids"]]
        tasks_all = np.array([str(t) for t in d["tasks"]])
        hrows = np.array([i for i, q in enumerate(qids_all) if q in holdout_set], dtype=np.int32)
        qids = [qids_all[r] for r in hrows]
        tasks = tasks_all[hrows]
        idx = d["indices"][hrows].astype(np.int32)
        raw = d["scores"][hrows].astype(np.float32)
        norm = minmax_per_row(raw)
        fam = (oof_fam[idx] == tasks[:, None]).astype(np.float32)
        s_fam = norm + 1.0 * fam

        pmat = np.zeros_like(norm, dtype=np.float32)
        for r, qid in enumerate(qids):
            prof = prof_map.get(qid)
            if not prof:
                continue
            for c in range(idx.shape[1]):
                si = int(idx[r, c])
                pmat[r, c] = score_profile_match(prof, skill_heads[si], skill_fulls[si], skill_toks[si])
        pmat_norm = minmax_per_row(pmat)

        m_fam = per_query_metrics(s_fam, idx, skill_ids, qids, gold)
        md.append(f"## {ret_name} 基线（严格未见 Holdout 600 条）")
        md.append("")
        md.append("| 变体 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs fam) | MRR@10 (Δ vs fam) | fail@10 |")
        md.append("|---|---|---|---|---|---:|")

        for cname, smat in [
            ("0_base", raw),
            ("1_family_oof", s_fam),
            ("2_fam+prof_norm(w=0.5)", s_fam + 0.5 * pmat_norm),
            ("3_fam+prof_raw(w=1.0)", s_fam + 1.0 * pmat),
        ]:
            m = per_query_metrics(smat, idx, skill_ids, qids, gold)
            is_new = cname not in ("0_base", "1_family_oof")
            _, s1 = paired_bootstrap_p(m["R@1"], m_fam["R@1"]) if is_new else (1.0, "")
            _, s5 = paired_bootstrap_p(m["R@5"], m_fam["R@5"]) if is_new else (1.0, "")
            _, s10 = paired_bootstrap_p(m["R@10"], m_fam["R@10"]) if is_new else (1.0, "")
            _, sm = paired_bootstrap_p(m["MRR@10"], m_fam["MRR@10"]) if is_new else (1.0, "")
            md.append(
                f"| `{cname}` | **{m['R@1'].mean():.4f}** ({m['R@1'].mean()-m_fam['R@1'].mean():+.4f} {s1}) | "
                f"**{m['R@5'].mean():.4f}** ({m['R@5'].mean()-m_fam['R@5'].mean():+.4f} {s5}) | "
                f"**{m['R@10'].mean():.4f}** ({m['R@10'].mean()-m_fam['R@10'].mean():+.4f} {s10}) | "
                f"**{m['MRR@10'].mean():.4f}** ({m['MRR@10'].mean()-m_fam['MRR@10'].mean():+.4f} {sm}) | "
                f"{m['fail@10'].mean():.1%} |"
            )
            rows_out.append({
                "retriever": ret_name, "variant": cname,
                "R@1": float(m["R@1"].mean()), "R@5": float(m["R@5"].mean()),
                "R@10": float(m["R@10"].mean()), "MRR@10": float(m["MRR@10"].mean()),
                "fail@10": float(m["fail@10"].mean()), "sig_R1": s1, "sig_R5": s5, "sig_R10": s10, "sig_MRR": sm,
            })

        m_best = per_query_metrics(s_fam + 0.5 * pmat_norm, idx, skill_ids, qids, gold)
        md.append("")
        md.append(f"### {ret_name} 分任务 Holdout（`1_family_oof` → `2_fam+prof_norm(w=0.5)`）")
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

    pd.DataFrame(rows_out).to_csv(AUD / "holdout600_query_profile_o1.csv", index=False, encoding="utf-8-sig")
    out_md = AUD / "holdout600_query_profile_o1_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"\nSaved: {out_md}")


if __name__ == "__main__":
    main()
