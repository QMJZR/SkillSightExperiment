#!/usr/bin/env python
"""Evaluate ToolRet external validity using the EXACT SAME Qwen3-Embedding-0.6B
retriever as SRA-Bench (encoded on V100 GPU 1) across:
  - Regime A: Clean Pool (3,794 tools, 0.0% web)
  - Regime B: Full Web-Polluted Pool (41,086 tools, 90.8% web)

Runs Stage 0 (Qwen3 Dense) -> Stage 1 (+ 5-fold OOF family prior, 1,252 queries) ->
Stage 2 (+ LLM functional slot matching on stratified 120 queries, reusing cache),
with 10,000-iteration paired bootstrap significance tests.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from external_toolret_eval import (
    BASE,
    EXT,
    QUERY_FILES,
    call_slot_llm,
    eval_metrics,
    load_queries,
    minmax_per_row,
)
from external_toolret_dense import paired_bootstrap_p, per_query_r1_r5_r10_mrr


def main() -> None:
    qids, tasks, qtexts, gold = load_queries()
    tc = pd.read_parquet(EXT / "tools_code.parquet")
    tw = pd.read_parquet(EXT / "tools_web.parquet")

    code_ids = tc["id"].astype(str).tolist()
    code_docs = tc["documentation"].astype(str).tolist()
    code_fams = np.array([sid.rsplit("_tool_", 1)[0] for sid in code_ids])

    web_ids = tw["id"].astype(str).tolist()
    web_docs = tw["documentation"].astype(str).tolist()
    web_fams = np.array(["web"] * len(web_ids))

    regimes = [
        (
            "RegimeA_CleanCode",
            EXT / "toolret_qwen3_regimeA_top100.npz",
            EXT / "_oof_fam_RegimeA_CleanCode.npy",
            code_ids,
            code_docs,
            code_fams,
            0.0,
        ),
        (
            "RegimeB_WebPolluted",
            EXT / "toolret_qwen3_regimeB_top100.npz",
            EXT / "_oof_fam_RegimeB_WebPolluted.npy",
            code_ids + web_ids,
            code_docs + web_docs,
            np.concatenate([code_fams, web_fams]),
            len(web_ids) / (len(code_ids) + len(web_ids)),
        ),
    ]

    rng = np.random.default_rng(0)
    pilot_rows = []
    for fam in sorted(QUERY_FILES):
        r_fam = np.where(tasks == fam)[0]
        pilot_rows.extend(sorted(rng.choice(r_fam, size=min(20, len(r_fam)), replace=False).tolist()))
    pilot_rows = np.array(pilot_rows, dtype=np.int32)
    all_rows = np.arange(len(qids), dtype=np.int32)

    s1_rows = []
    state = {}
    for rname, npz_path, oof_path, tids, tdocs, tfams, wshare in regimes:
        d = np.load(npz_path, allow_pickle=True)
        idx = d["indices"].astype(np.int32)
        raw = d["scores"].astype(np.float32)
        norm = minmax_per_row(raw)
        pred_fam = np.load(oof_path, allow_pickle=True).astype(str)
        fam_oof = (pred_fam[idx] == tasks[:, None]).astype(np.float32)
        s_fam = norm + 1.0 * fam_oof

        _, _, r10_b, _ = per_query_r1_r5_r10_mrr(raw, idx, tids, qids, gold, all_rows)
        _, _, r10_f, _ = per_query_r1_r5_r10_mrr(s_fam, idx, tids, qids, gold, all_rows)
        p_s1, sig_s1 = paired_bootstrap_p(r10_f, r10_b)

        for lname, smat, pv, sg in [("0_qwen3_dense", raw, 1.0, ""), ("1_family_oof", s_fam, p_s1, sig_s1)]:
            m = eval_metrics(np.argsort(-smat, axis=1), all_rows, idx, tids, qids, gold, tfams, tasks)
            s1_rows.append({"regime": rname, "web_share": wshare, "layer": lname, **m, "p_R10": pv, "sig_R10": sg})
        state[rname] = (tids, tdocs, tfams, idx, raw, norm, s_fam)

    # Stage 2 slot pilot (reusing cache)
    cache_jsonl = EXT / "toolret_slot_scores_glm53flash.jsonl"
    score_map: Dict[Tuple[str, str], Tuple[int, int, int]] = {}
    if cache_jsonl.exists():
        for ln in cache_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok"):
                    score_map[(str(o["qid"]), str(o["tid"]))] = (int(o["a"]), int(o["i"]), int(o["o"]))

    pair_docs: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for rname, (tids, tdocs, tfams, idx, raw, norm, s_fam) in state.items():
        ord_f = np.argsort(-s_fam, axis=1)
        for r in pilot_rows:
            qid = qids[r]
            for pos in range(10):
                ti = int(idx[r, ord_f[r, pos]])
                key = (qid, tids[ti])
                if key not in pair_docs:
                    pair_docs[key] = (qtexts[r], tdocs[ti])

    todo = [k for k in pair_docs if k not in score_map]
    print(f"Qwen3 ToolRet Pilot-120 Top-10 pairs: total={len(pair_docs)}, cached={len(pair_docs)-len(todo)}, todo={len(todo)}", flush=True)
    if todo:
        cfg_all = json.loads((BASE / "llm" / "providers.json").read_text(encoding="utf-8"))
        cfg = dict(cfg_all["glm"])
        cfg["model"] = "glm-5.3-flash"
        cfg["_resolved_key"] = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
        lock = threading.Lock()
        done_c, err_c = 0, 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=12) as ex, cache_jsonl.open("a", encoding="utf-8") as fh:
            futs = {ex.submit(call_slot_llm, cfg, pair_docs[k][0], pair_docs[k][1]): k for k in todo}
            for fut in as_completed(futs):
                qid, tid = futs[fut]
                try:
                    a, i_s, o_s = fut.result()
                    with lock:
                        fh.write(json.dumps({"qid": qid, "tid": tid, "ok": True, "a": a, "i": i_s, "o": o_s}) + "\n")
                        fh.flush()
                        score_map[(qid, tid)] = (a, i_s, o_s)
                        done_c += 1
                        if done_c % 100 == 0 or done_c == len(todo):
                            print(f"  slot progress: {done_c}/{len(todo)} ok, {err_c} err ({time.time()-t0:.1f}s)", flush=True)
                except Exception:
                    with lock:
                        err_c += 1

    s2_rows = []
    for rname, (tids, tdocs, tfams, idx, raw, norm, s_fam) in state.items():
        ord_f = np.argsort(-s_fam, axis=1)
        slot_m = np.zeros_like(norm, dtype=np.float32)
        top10 = np.zeros_like(norm, dtype=bool)
        for r in pilot_rows:
            qid = qids[r]
            for pos in range(10):
                c = int(ord_f[r, pos])
                top10[r, c] = True
                sc = score_map.get((qid, tids[int(idx[r, c])]))
                if sc:
                    a, i_s, o_s = sc
                    slot_m[r, c] = (0.5 * a + 0.3 * i_s + 0.2 * o_s) / 2.0
        base_t10 = s_fam + np.where(top10, 1.0, 0.0).astype(np.float32)
        r1_f, r5_f, _, mrr_f = per_query_r1_r5_r10_mrr(s_fam, idx, tids, qids, gold, pilot_rows)
        for lname, smat in [
            ("0_qwen3_dense", raw),
            ("1_family_oof", s_fam),
            ("2_fam+slot(w=0.5)", base_t10 + 0.5 * slot_m),
            ("3_fam+slot(w=1.0)", base_t10 + 1.0 * slot_m),
        ]:
            m = eval_metrics(np.argsort(-smat, axis=1), pilot_rows, idx, tids, qids, gold, tfams, tasks)
            row = {"regime": rname, "layer": lname, **m}
            if lname.startswith("2_") or lname.startswith("3_"):
                r1_a, r5_a, _, mrr_a = per_query_r1_r5_r10_mrr(smat, idx, tids, qids, gold, pilot_rows)
                p1, s1 = paired_bootstrap_p(r1_a, r1_f)
                p5, s5 = paired_bootstrap_p(r5_a, r5_f)
                pm, sm = paired_bootstrap_p(mrr_a, mrr_f)
                row.update({"p_R1": p1, "sig_R1": s1, "p_R5": p5, "sig_R5": s5, "p_MRR": pm, "sig_MRR": sm})
            s2_rows.append(row)

    df1 = pd.DataFrame(s1_rows)
    df2 = pd.DataFrame(s2_rows)
    df1.to_csv(EXT / "external_toolret_qwen3_stage1.csv", index=False, encoding="utf-8-sig")
    df2.to_csv(EXT / "external_toolret_qwen3_stage2_slot.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P3-2：外部基准 ToolRet 同款 `Qwen3-Embedding-0.6B`（V100 GPU 1 全量 41,086 工具）双池对照",
        "",
        "## 1. 全量 1,252 条：Stage 1 折外领域先验（Qwen3-Embedding-0.6B 基线）",
        "",
        "| 候选池环境 | web 占比 | 层级 | R@1 | R@5 | R@10 | ΔR@10 | fail@10 | Top-5 同族 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rname in ("RegimeA_CleanCode", "RegimeB_WebPolluted"):
        sub = df1[df1["regime"] == rname]
        b10 = float(sub.iloc[0]["R@10"])
        for _, r in sub.iterrows():
            md.append(
                f"| `{rname}` | {r['web_share']:.1%} | `{r['layer']}` | {r['R@1']:.4f} | {r['R@5']:.4f} | "
                f"**{r['R@10']:.4f}** | {r['R@10']-b10:+.4f} {r['sig_R10']} | {r['fail@10']:.1%} | {r['top5_same_fam']:.1%} |"
            )

    md += [
        "",
        "## 2. 分层 120 条 Pilot：Stage 2 功能槽重排（叠加在 Qwen3-0.6B + family_oof 之上）",
        "",
        "| 候选池环境 | 层级 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 | MRR@10 (Δ vs fam) |",
        "|---|---|---|---|---:|---|",
    ]
    for rname in ("RegimeA_CleanCode", "RegimeB_WebPolluted"):
        sub = df2[df2["regime"] == rname]
        fr = sub[sub["layer"] == "1_family_oof"].iloc[0]
        for _, r in sub.iterrows():
            s1_t = r.get("sig_R1", "") if pd.notna(r.get("sig_R1")) else ""
            s5_t = r.get("sig_R5", "") if pd.notna(r.get("sig_R5")) else ""
            sm_t = r.get("sig_MRR", "") if pd.notna(r.get("sig_MRR")) else ""
            md.append(
                f"| `{rname}` | `{r['layer']}` | **{r['R@1']:.4f}** ({r['R@1']-fr['R@1']:+.4f} {s1_t}) | "
                f"**{r['R@5']:.4f}** ({r['R@5']-fr['R@5']:+.4f} {s5_t}) | {r['R@10']:.4f} | "
                f"**{r['MRR@10']:.4f}** ({r['MRR@10']-fr['MRR@10']:+.4f} {sm_t}) |"
            )

    out_md = EXT / "external_toolret_qwen3_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"\nSaved: {out_md}")


if __name__ == "__main__":
    main()
