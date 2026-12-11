#!/usr/bin/env python
"""P1-1: Structured Functional Slot Matching Pilot on TOP OF SkillSight + family_oof
(Validation 200 queries x Top-15).

Reuses the existing `val_slot_scores_glm53flash.jsonl` cache from the Dense pilot,
only querying `glm-5.3-flash` for newly exposed SkillSight Top-15 candidates, and
runs 10,000-iteration paired bootstrap significance tests.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from val_slot_rerank_pilot import (
    AUD,
    BASE,
    LBL,
    SR,
    TASKS,
    call_slot_llm,
    load_provider_cfg,
    minmax_per_row,
)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Tuple[float, float, float, float, str]:
    diff = (a - b).astype(np.float64)
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = diff[idx].mean(axis=1)
    lo, hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
    p = min(1.0, 2.0 * min(float(np.mean(bm <= 0.0)), float(np.mean(bm >= 0.0))))
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    return obs, lo, hi, p, sig


def per_query_metrics(sc_mat: np.ndarray, idx: np.ndarray, skill_ids: List[str], qids: List[str], gold: Dict[str, Set[str]]) -> Dict[str, np.ndarray]:
    order = np.argsort(-sc_mat, axis=1)[:, :10]
    n = len(qids)
    r1 = np.zeros(n, dtype=np.float64)
    r5 = np.zeros(n, dtype=np.float64)
    r10 = np.zeros(n, dtype=np.float64)
    mrr = np.zeros(n, dtype=np.float64)
    f10 = np.zeros(n, dtype=np.float64)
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
    ap.add_argument("--top-m", type=int, default=15)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--cache-jsonl", default=str(AUD / "val_slot_scores_glm53flash.jsonl"))
    args = ap.parse_args()

    print("[1/3] Loading corpus, instances, SkillSight Top-100, and OOF families...")
    with zipfile.ZipFile(SR / "data" / "bench" / "corpus" / "corpus.json.zip") as zf:
        with zf.open("corpus.json") as fh:
            corpus = json.load(fh)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}

    gold: Dict[str, Set[str]] = {}
    qtext: Dict[str, str] = {}
    for t in TASKS:
        inst = json.loads((SR / "data" / "bench" / "instances" / f"{t}.json").read_text(encoding="utf-8"))
        for x in inst:
            qid = str(x["instance_id"])
            gold[qid] = {str(g) for g in x.get("skill_annotations", [])}
            qtext[qid] = str(x.get("question", ""))

    ps = pd.read_csv(LBL / "pilot_sample.csv")
    ps["query_id"] = ps["query_id"].astype(str)
    val_qids = set(ps[ps["split"] == "validation"]["query_id"])

    d = np.load(AUD / "skillsight_top100.npz", allow_pickle=True)
    qids_all = [str(q) for q in d["query_ids"]]
    tasks_all = np.array([str(t) for t in d["tasks"]])
    val_rows = np.array([i for i, q in enumerate(qids_all) if q in val_qids], dtype=np.int32)

    qids = [qids_all[r] for r in val_rows]
    tasks = tasks_all[val_rows]
    idx = d["indices"][val_rows].astype(np.int32)
    raw = d["scores"][val_rows].astype(np.float32)
    norm = minmax_per_row(raw)

    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    fam_match = (oof_fam[idx] == tasks[:, None]).astype(np.float32)
    fam_score = norm + 1.0 * fam_match
    fam_order = np.argsort(-fam_score, axis=1)

    target_pairs: List[Tuple[str, str]] = []
    seen = set()
    for r, qid in enumerate(qids):
        for pos in range(min(args.top_m, idx.shape[1])):
            sid = skill_ids[int(idx[r, fam_order[r, pos]])]
            if (qid, sid) not in seen:
                seen.add((qid, sid))
                target_pairs.append((qid, sid))

    cache_path = Path(args.cache_jsonl)
    score_map: Dict[Tuple[str, str], Tuple[int, int, int]] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok"):
                    score_map[(str(o["query_id"]), str(o["skill_id"]))] = (
                        int(o["action"]), int(o["input_source"]), int(o["output_contract"])
                    )

    todo = [p for p in target_pairs if p not in score_map]
    print(f"[2/3] SkillSight Val-200 Top-{args.top_m} pairs: total={len(target_pairs)}, cached={len(target_pairs)-len(todo)}, todo={len(todo)}")

    if todo:
        cfg = load_provider_cfg(Path(args.config), args.provider, args.model)
        lock = threading.Lock()
        done_cnt, err_cnt = 0, 0
        t0 = time.time()

        def work(pair: Tuple[str, str]):
            qid, sid = pair
            a, inp, out = call_slot_llm(cfg, qtext[qid], corpus[sid2idx[sid]])
            return qid, sid, a, inp, out

        with ThreadPoolExecutor(max_workers=args.workers) as ex, cache_path.open("a", encoding="utf-8") as fh:
            futs = {ex.submit(work, p): p for p in todo}
            for fut in as_completed(futs):
                qid, sid = futs[fut]
                try:
                    _, _, a, inp, out = fut.result()
                    rec = {
                        "query_id": qid, "skill_id": sid, "ok": True,
                        "action": a, "input_source": inp, "output_contract": out, "model": cfg["model"],
                    }
                    with lock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        score_map[(qid, sid)] = (a, inp, out)
                        done_cnt += 1
                        if done_cnt % 100 == 0 or done_cnt == len(todo):
                            print(f"      progress: {done_cnt}/{len(todo)} ok, {err_cnt} err ({time.time()-t0:.1f}s)", flush=True)
                except Exception:
                    with lock:
                        err_cnt += 1

    print("[3/3] Evaluating SkillSight + family_oof + slot_score & bootstrap significance...")
    slot_w = np.zeros_like(norm, dtype=np.float32)
    slot_eq = np.zeros_like(norm, dtype=np.float32)
    topm_mask = np.zeros_like(norm, dtype=bool)
    for r, qid in enumerate(qids):
        for pos in range(min(args.top_m, idx.shape[1])):
            c = int(fam_order[r, pos])
            topm_mask[r, c] = True
            sc = score_map.get((qid, skill_ids[int(idx[r, c])]))
            if sc:
                a, inp, out = sc
                slot_w[r, c] = (0.5 * a + 0.3 * inp + 0.2 * out) / 2.0
                slot_eq[r, c] = (a + inp + out) / 6.0

    base_topm = fam_score + np.where(topm_mask, 1.0, 0.0).astype(np.float32)
    configs = [
        ("0_skillsight_base", raw),
        ("1_family_oof", fam_score),
        ("2_fam+slot_w(w=0.1)", base_topm + 0.1 * slot_w),
        ("3_fam+slot_w(w=0.2)", base_topm + 0.2 * slot_w),
        ("4_fam+slot_w(w=0.5)", base_topm + 0.5 * slot_w),
        ("5_fam+slot_w(w=1.0)", base_topm + 1.0 * slot_w),
        ("6_fam+slot_eq(w=0.5)", base_topm + 0.5 * slot_eq),
    ]

    all_idx = np.arange(len(qids))
    nc_idx = np.where(tasks != "bigcodebench")[0]
    m_fam = per_query_metrics(fam_score, idx, skill_ids, qids, gold)

    rows = []
    for cname, smat in configs:
        m = per_query_metrics(smat, idx, skill_ids, qids, gold)
        for sname, sub in [("ALL_200", all_idx), ("non_code_158", nc_idx)] + [(t, np.where(tasks == t)[0]) for t in TASKS]:
            row = {
                "scope": sname,
                "variant": cname,
                "n": int(len(sub)),
                "R@1": float(m["R@1"][sub].mean()),
                "R@5": float(m["R@5"][sub].mean()),
                "R@10": float(m["R@10"][sub].mean()),
                "MRR@10": float(m["MRR@10"][sub].mean()),
                "fail@10": float(m["fail@10"][sub].mean()),
            }
            if cname == "4_fam+slot_w(w=0.5)":
                _, _, _, p1, s1 = paired_bootstrap(m["R@1"][sub], m_fam["R@1"][sub])
                _, _, _, p5, s5 = paired_bootstrap(m["R@5"][sub], m_fam["R@5"][sub])
                _, _, _, p10, s10 = paired_bootstrap(m["R@10"][sub], m_fam["R@10"][sub])
                _, _, _, pm, sm = paired_bootstrap(m["MRR@10"][sub], m_fam["MRR@10"][sub])
                row.update({"p_R1": p1, "sig_R1": s1, "p_R5": p5, "sig_R5": s5, "p_R10": p10, "sig_R10": s10, "p_MRR": pm, "sig_MRR": sm})
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(AUD / "val_slot_skillsight_pilot.csv", index=False, encoding="utf-8-sig")

    md = [
        f"# P1-1：SkillSight + 族先验之上的结构化功能槽匹配 Pilot（Validation 200 × Top-{args.top_m}）",
        "",
        "## 1. 全量 200 条与非代码 5 任务（158 条）净增益（SkillSight 基线）",
        "",
        "| 范围 | 变体 | R@1 | R@5 | R@10 | ΔR@10 (vs fam) | MRR@10 | fail@10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sc in ("ALL_200", "non_code_158"):
        sub = df[df["scope"] == sc]
        f10 = float(sub[sub["variant"] == "1_family_oof"].iloc[0]["R@10"])
        for _, r in sub.iterrows():
            md.append(
                f"| `{sc}` | `{r['variant']}` | **{r['R@1']:.4f}** | **{r['R@5']:.4f}** | "
                f"**{r['R@10']:.4f}** | {float(r['R@10'])-f10:+.4f} | {r['MRR@10']:.4f} | {r['fail@10']:.1%} |"
            )

    md += [
        "",
        "## 2. 分任务对比与显著性（`1_family_oof` vs `4_fam+slot_w(w=0.5)`）",
        "",
        "| 任务 | n | R@1 (fam → +slot) | R@5 (fam → +slot) | R@10 (fam → +slot) | MRR@10 (fam → +slot) |",
        "|---|---:|---|---|---|---|",
    ]
    for sc in ["ALL_200", "non_code_158"] + TASKS:
        b = df[(df["scope"] == sc) & (df["variant"] == "1_family_oof")].iloc[0]
        a = df[(df["scope"] == sc) & (df["variant"] == "4_fam+slot_w(w=0.5)")].iloc[0]
        md.append(
            f"| `{sc}` | {int(b['n'])} | {b['R@1']:.3f} → **{a['R@1']:.3f}** ({a['R@1']-b['R@1']:+.3f} {a['sig_R1']}) | "
            f"{b['R@5']:.3f} → **{a['R@5']:.3f}** ({a['R@5']-b['R@5']:+.3f} {a['sig_R5']}) | "
            f"{b['R@10']:.3f} → **{a['R@10']:.3f}** ({a['R@10']-b['R@10']:+.3f} {a['sig_R10']}) | "
            f"{b['MRR@10']:.3f} → **{a['MRR@10']:.3f}** ({a['MRR@10']-b['MRR@10']:+.3f} {a['sig_MRR']}) |"
        )

    out_md = AUD / "val_slot_skillsight_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"\nSaved: {out_md}")


if __name__ == "__main__":
    main()
