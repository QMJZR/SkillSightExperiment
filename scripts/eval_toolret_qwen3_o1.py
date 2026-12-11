#!/usr/bin/env python
"""P4-2: Full 1,252-query O(1) Query-Side Functional Requirement Profile (func_v3)
on External Benchmark ToolRet (ACL 2025) with Qwen3-Embedding-0.6B Top-100 candidates.

Evaluates symmetric cross-benchmark transfer of our main O(1) method across:
  - Regime A: Clean Pool (3,794 code tools, 0.0% web)
  - Regime B: Full Web-Polluted Pool (41,086 tools, 90.8% web)
with 10,000-iteration paired bootstrap significance tests (full 1,252 queries + per-task).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
EXT = BASE / "outputs" / "external_toolret"
sys.path.insert(0, str(AUD))
sys.path.insert(0, str(EXT))

from external_toolret_dense import paired_bootstrap_p, per_query_r1_r5_r10_mrr
from external_toolret_eval import QUERY_FILES, eval_metrics, load_queries, minmax_per_row
from val_query_profile_o1 import TOKEN_RE, call_profile_llm, score_profile_match


def prepare_tool_index(docs: List[str]) -> Tuple[List[str], List[str], List[Set[str]]]:
    heads, fulls, toks = [], [], []
    for d in docs:
        low = d.lower()
        heads.append(low[:400])
        fulls.append(low[:4000])
        toks.append(set(TOKEN_RE.findall(low[:4000])))
    return heads, fulls, toks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out-jsonl", default=str(EXT / "toolret1252_query_profiles_glm53flash.jsonl"))
    args = ap.parse_args()

    qids, tasks, qtexts, gold = load_queries()
    out_path = Path(args.out_jsonl)
    prof_map: Dict[str, dict] = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok") and isinstance(o.get("profile"), dict):
                    prof_map[str(o["qid"])] = o["profile"]

    todo_idx = [i for i, q in enumerate(qids) if q not in prof_map]
    print(f"[1/3] ToolRet 1,252 O(1) profiles: total={len(qids)}, cached={len(qids)-len(todo_idx)}, todo={len(todo_idx)}", flush=True)
    if todo_idx:
        cfg_all = json.loads((BASE / "llm" / "providers.json").read_text(encoding="utf-8"))
        cfg = dict(cfg_all["glm"])
        cfg["model"] = "glm-5.3-flash"
        cfg["_resolved_key"] = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
        if not cfg["_resolved_key"]:
            raise RuntimeError("Missing API key")
        lock = threading.Lock()
        done_c, err_c = 0, 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex, out_path.open("a", encoding="utf-8") as fh:
            futs = {ex.submit(call_profile_llm, cfg, qtexts[i]): i for i in todo_idx}
            for fut in as_completed(futs):
                i = futs[fut]
                qid = qids[i]
                try:
                    prof = fut.result()
                    with lock:
                        fh.write(json.dumps({"qid": qid, "ok": True, "profile": prof}, ensure_ascii=False) + "\n")
                        fh.flush()
                        prof_map[qid] = prof
                        done_c += 1
                        if done_c % 100 == 0 or done_c == len(todo_idx):
                            rate = done_c / max(time.time() - t0, 1e-3)
                            print(f"  progress: {done_c}/{len(todo_idx)} ok, {err_c} err ({time.time()-t0:.1f}s, {rate:.1f} q/s)", flush=True)
                except Exception as exc:
                    with lock:
                        err_c += 1
                        if err_c <= 10:
                            print(f"  ERROR {qid}: {exc}", flush=True)
        print(f"  Profile generation done: {len(prof_map)}/{len(qids)}, errors={err_c}", flush=True)

    print("[2/3] Loading ToolRet corpora and Qwen3-Embedding-0.6B Top-100...", flush=True)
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

    all_rows = np.arange(len(qids), dtype=np.int32)
    summary_rows = []
    per_task_rows = []

    print("[3/3] Scoring Top-100 candidates with O(1) profiles & running bootstrap tests...", flush=True)
    for rname, npz_path, oof_path, tids, tdocs, tfams, wshare in regimes:
        d = np.load(npz_path, allow_pickle=True)
        idx = d["indices"].astype(np.int32)
        raw = d["scores"].astype(np.float32)
        norm = minmax_per_row(raw)
        pred_fam = np.load(oof_path, allow_pickle=True).astype(str)
        fam_oof = (pred_fam[idx] == tasks[:, None]).astype(np.float32)
        s_fam = norm + 1.0 * fam_oof

        # Only pre-tokenize candidate tools that actually appear in Top-100
        uniq_ti = np.unique(idx)
        ti_head: Dict[int, str] = {}
        ti_full: Dict[int, str] = {}
        ti_toks: Dict[int, Set[str]] = {}
        for ti in uniq_ti:
            low = tdocs[int(ti)].lower()
            ti_head[int(ti)] = low[:400]
            ti_full[int(ti)] = low[:4000]
            ti_toks[int(ti)] = set(TOKEN_RE.findall(low[:4000]))

        t_m0 = time.time()
        prof_mat = np.zeros_like(norm, dtype=np.float32)
        for r in range(len(qids)):
            prof = prof_map.get(qids[r])
            if not prof:
                continue
            row_idx = idx[r]
            for c in range(row_idx.shape[0]):
                ti = int(row_idx[c])
                prof_mat[r, c] = score_profile_match(prof, ti_head[ti], ti_full[ti], ti_toks[ti])
        match_ms = (time.time() - t_m0) * 1000.0 / len(qids)
        prof_norm = minmax_per_row(prof_mat)
        print(f"  {rname}: offline Top-100 matching = {match_ms:.2f} ms/query (unique candidates={len(uniq_ti)})", flush=True)

        r1_f, r5_f, r10_f, mrr_f = per_query_r1_r5_r10_mrr(s_fam, idx, tids, qids, gold, all_rows)

        configs = [
            ("0_qwen3_dense", raw),
            ("1_family_oof", s_fam),
            ("2_fam+o1(w=0.3)", s_fam + 0.3 * prof_norm),
            ("3_fam+o1(w=0.5)", s_fam + 0.5 * prof_norm),
            ("4_fam+o1(w=0.7)", s_fam + 0.7 * prof_norm),
            ("5_fam+o1_raw(w=0.5)", s_fam + 0.5 * prof_mat),
        ]
        for lname, smat in configs:
            m = eval_metrics(np.argsort(-smat, axis=1), all_rows, idx, tids, qids, gold, tfams, tasks)
            row = {"regime": rname, "web_share": wshare, "match_ms": match_ms, "layer": lname, **m}
            if lname.startswith(("2_", "3_", "4_", "5_")):
                r1_a, r5_a, r10_a, mrr_a = per_query_r1_r5_r10_mrr(smat, idx, tids, qids, gold, all_rows)
                p1, sg1 = paired_bootstrap_p(r1_a, r1_f)
                p5, sg5 = paired_bootstrap_p(r5_a, r5_f)
                p10, sg10 = paired_bootstrap_p(r10_a, r10_f)
                pm, sgm = paired_bootstrap_p(mrr_a, mrr_f)
                row.update({
                    "dR1": float(np.mean(r1_a - r1_f)), "p_R1": p1, "sig_R1": sg1,
                    "dR5": float(np.mean(r5_a - r5_f)), "p_R5": p5, "sig_R5": sg5,
                    "dR10": float(np.mean(r10_a - r10_f)), "p_R10": p10, "sig_R10": sg10,
                    "dMRR": float(np.mean(mrr_a - mrr_f)), "p_MRR": pm, "sig_MRR": sgm,
                })
            summary_rows.append(row)

        # Per-sub-benchmark breakdown for frozen w=0.5 (same frozen weight as SRA-Bench Holdout!)
        s_o1 = s_fam + 0.5 * prof_norm
        r1_a, r5_a, r10_a, mrr_a = per_query_r1_r5_r10_mrr(s_o1, idx, tids, qids, gold, all_rows)
        for fam in sorted(QUERY_FILES):
            mask = tasks == fam
            per_task_rows.append({
                "regime": rname,
                "task": fam,
                "n": int(mask.sum()),
                "fam_R1": float(r1_f[mask].mean()),
                "o1_R1": float(r1_a[mask].mean()),
                "dR1": float((r1_a[mask] - r1_f[mask]).mean()),
                "fam_R5": float(r5_f[mask].mean()),
                "o1_R5": float(r5_a[mask].mean()),
                "dR5": float((r5_a[mask] - r5_f[mask]).mean()),
                "fam_R10": float(r10_f[mask].mean()),
                "o1_R10": float(r10_a[mask].mean()),
                "dR10": float((r10_a[mask] - r10_f[mask]).mean()),
                "fam_MRR": float(mrr_f[mask].mean()),
                "o1_MRR": float(mrr_a[mask].mean()),
                "dMRR": float((mrr_a[mask] - mrr_f[mask]).mean()),
            })

    df_sum = pd.DataFrame(summary_rows)
    df_task = pd.DataFrame(per_task_rows)
    df_sum.to_csv(EXT / "external_toolret_qwen3_o1_summary.csv", index=False, encoding="utf-8-sig")
    df_task.to_csv(EXT / "external_toolret_qwen3_o1_per_task.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P4-2：外部基准 ToolRet 全量 1,252 条 $O(1)$ 查询侧功能画像（`func_v3` 对称泛化验证）",
        "",
        "- **底座检索器**：与 SRA-Bench 完全同款 `Qwen3-Embedding-0.6B`（V100 GPU 1 编码全量 41,086 工具）",
        "- **LLM 推理开销**：每条查询仅 1 次 `glm-5.3-flash` 调用（$O(1)$），离线 Top-100 全候选匹配",
        "- **统计检验**：10,000 次配对双侧 Bootstrap（对照基线为 `1_family_oof`）",
        "",
        "## 1. 全量 1,252 条总表（干净池 vs 90.8% Web 污染池）",
        "",
        "| 候选池环境 | 层级 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs fam) | MRR@10 (Δ vs fam) | fail@10 |",
        "|---|---|---|---|---|---|---:|",
    ]
    for rname in ("RegimeA_CleanCode", "RegimeB_WebPolluted"):
        sub = df_sum[df_sum["regime"] == rname]
        fr = sub[sub["layer"] == "1_family_oof"].iloc[0]
        for _, r in sub.iterrows():
            def fmt(col, scol):
                sg = r.get(scol, "") if pd.notna(r.get(scol)) else ""
                if r["layer"].startswith(("0_", "1_")):
                    return f"{r[col]:.4f}"
                return f"**{r[col]:.4f}** ({r[col]-fr[col]:+.4f} {sg})"
            md.append(
                f"| `{rname}` | `{r['layer']}` | {fmt('R@1','sig_R1')} | {fmt('R@5','sig_R5')} | "
                f"{fmt('R@10','sig_R10')} | {fmt('MRR@10','sig_MRR')} | {r['fail@10']:.1%} |"
            )

    md += [
        "",
        "## 2. 分任务拆解（固定 SRA-Bench 迁移权重 `w=0.5`，全量 1,252 条）",
        "",
        "| 候选池环境 | 子任务 | n | R@1 (fam→O1) | ΔR@1 | R@5 (fam→O1) | ΔR@5 | R@10 (fam→O1) | ΔR@10 | ΔMRR@10 |",
        "|---|---|---:|---|---:|---|---:|---|---:|---:|",
    ]
    for _, r in df_task.iterrows():
        md.append(
            f"| `{r['regime']}` | `{r['task']}` | {int(r['n'])} | "
            f"{r['fam_R1']:.4f}→{r['o1_R1']:.4f} | {r['dR1']:+.4f} | "
            f"{r['fam_R5']:.4f}→{r['o1_R5']:.4f} | {r['dR5']:+.4f} | "
            f"{r['fam_R10']:.4f}→{r['o1_R10']:.4f} | {r['dR10']:+.4f} | {r['dMRR']:+.4f} |"
        )

    out_md = EXT / "external_toolret_qwen3_o1_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"\nSaved: {out_md}")


if __name__ == "__main__":
    main()
