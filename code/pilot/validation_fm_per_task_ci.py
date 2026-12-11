#!/usr/bin/env python
"""Per-task Functional Mismatch (FM) estimates and 95% Wilson CIs on the
validation fail set (n=144 queries), complementing validation_fm_estimate.py.

Reports for each task (and overall):
1. n_fail: total Dense-fail queries in the validation 200-query split.
2. n_with_cand: fail queries that entered the LLM candidate set (100% human-audited).
3. cand_fm / cand_r1: human-confirmed FM present / FM@rank1 inside candidate set.
4. n_without: fail queries with no LLM candidate.
5. sampled_without / sampled_fm / sampled_r1: audited uncandidate subsample (21 queries).
6. Pooled-miss-rate stratified estimate + Wilson 95% CI (stable for all tasks),
   plus task-specific uncandidate-rate estimate (shown for transparency).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL = BASE / "标注"
LAB105 = Path(r"C:\Users\22644\Desktop\skillret_标注任务_105对\标注表_105对.xlsx")

TASKS = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = max(0.0, min(1.0, k / n))
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main() -> None:
    # 1. Determine the exact 144 validation fail queries and their tasks
    val_key = pd.read_csv(LBL / "annotation_validation_key.csv")
    val_key["query_id"] = val_key["query_id"].astype(str)
    # A query is Dense-fail@5 if none of its top-5 pairs has is_gold == 1
    q_agg = val_key.groupby(["query_id", "task"], as_index=False)["is_gold"].max()
    fail_df = q_agg[q_agg["is_gold"] == 0].copy()
    fail_qids = set(fail_df["query_id"])
    assert len(fail_qids) == 144, f"Expected 144 fail queries, got {len(fail_qids)}"

    # 2. Candidate-set human labels (corrected)
    corr = pd.read_csv(AUD / "human_labels_corrected.csv")
    corr["query_id"] = corr["query_id"].astype(str)
    corr["h_fm"] = corr["fm"].astype(str).str.strip().str.lower()
    corr["rank_dense"] = corr["rank_dense"].astype(int)
    corr_fail = corr[corr["stratum"] == "fail"].copy()

    # 3. Uncandidate audited sample (21 queries, 105 pairs)
    lab = pd.read_excel(LAB105)
    lab["query_id"] = lab["query_id"].astype(str)
    lab["h_fm"] = lab["fm"].astype(str).str.strip().str.lower()
    lab["rank_dense"] = lab["rank_dense"].astype(int)

    n_samp_all = lab["query_id"].nunique()
    q_samp_fm_all = set(lab[lab["h_fm"] == "yes"]["query_id"])
    q_samp_r1_all = set(lab[(lab["h_fm"] == "yes") & (lab["rank_dense"] == 1)]["query_id"])
    pooled_rate_fm = len(q_samp_fm_all) / n_samp_all
    pooled_rate_r1 = len(q_samp_r1_all) / n_samp_all

    rows = []
    for task in TASKS + ["ALL"]:
        if task == "ALL":
            f_sub = fail_df
            c_sub = corr_fail
            l_sub = lab
        else:
            f_sub = fail_df[fail_df["task"] == task]
            c_sub = corr_fail[corr_fail["task"] == task]
            l_sub = lab[lab["task"] == task]

        n_fail = int(f_sub["query_id"].nunique())
        cand_q = set(c_sub["query_id"])
        n_with_cand = len(cand_q)
        n_without = n_fail - n_with_cand

        cand_fm_q = set(c_sub[c_sub["h_fm"] == "yes"]["query_id"])
        cand_r1_q = set(c_sub[(c_sub["h_fm"] == "yes") & (c_sub["rank_dense"] == 1)]["query_id"])

        n_samp = int(l_sub["query_id"].nunique())
        samp_fm_q = set(l_sub[l_sub["h_fm"] == "yes"]["query_id"])
        samp_r1_q = set(l_sub[(l_sub["h_fm"] == "yes") & (l_sub["rank_dense"] == 1)]["query_id"])

        # Exact confirmed lower bound (candidate confirmed + sampled-uncandidate confirmed)
        lb_fm = len(cand_fm_q | samp_fm_q)
        lb_r1 = len(cand_r1_q | samp_r1_q)

        # Stratified estimate using pooled uncandidate miss rate (19.0% / 9.5%)
        est_fm_pooled = len(cand_fm_q) + n_without * pooled_rate_fm
        est_r1_pooled = len(cand_r1_q) + n_without * pooled_rate_r1
        fm_lo, fm_hi = wilson(round(est_fm_pooled), n_fail)
        r1_lo, r1_hi = wilson(round(est_r1_pooled), n_fail)

        # Task-specific uncandidate miss rate estimate (noisy when n_samp is small)
        if n_samp > 0:
            est_fm_spec = len(cand_fm_q) + n_without * (len(samp_fm_q) / n_samp)
            est_r1_spec = len(cand_r1_q) + n_without * (len(samp_r1_q) / n_samp)
            spec_lo, spec_hi = wilson(round(est_fm_spec), n_fail)
        else:
            est_fm_spec = float("nan")
            est_r1_spec = float("nan")
            spec_lo, spec_hi = float("nan"), float("nan")

        rows.append({
            "task": task,
            "n_fail": n_fail,
            "n_with_cand": n_with_cand,
            "n_without": n_without,
            "cand_fm_q": len(cand_fm_q),
            "cand_r1_q": len(cand_r1_q),
            "samp_without_q": n_samp,
            "samp_fm_q": len(samp_fm_q),
            "samp_r1_q": len(samp_r1_q),
            "confirmed_lb_fm": lb_fm,
            "confirmed_lb_fm_pct": lb_fm / n_fail if n_fail else float("nan"),
            "est_fm_pooled": round(est_fm_pooled, 2),
            "est_fm_pooled_pct": est_fm_pooled / n_fail if n_fail else float("nan"),
            "fm_pooled_ci_lo": fm_lo,
            "fm_pooled_ci_hi": fm_hi,
            "est_r1_pooled": round(est_r1_pooled, 2),
            "est_r1_pooled_pct": est_r1_pooled / n_fail if n_fail else float("nan"),
            "r1_pooled_ci_lo": r1_lo,
            "r1_pooled_ci_hi": r1_hi,
            "est_fm_task_spec_pct": est_fm_spec / n_fail if n_fail and not math.isnan(est_fm_spec) else float("nan"),
            "fm_task_spec_ci_lo": spec_lo,
            "fm_task_spec_ci_hi": spec_hi,
        })

    out_df = pd.DataFrame(rows)
    out_csv = AUD / "validation_fm_per_task_ci.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    md = [
        "# Validation 分任务 FM 估计与 95% Wilson 置信区间",
        "",
        f"- 总失败 query：`144`（候选集全审 `59` + 无候选 `85`，无候选抽查 `21` 条，合并漏检率 FM present = `{pooled_rate_fm:.1%}`，FM@rank1 = `{pooled_rate_r1:.1%}`）。",
        "- 下表同时给出**合并漏检率分层估计**（对小样本任务更稳健）与**纯人工确认下界**（零外推）。其中 `bigcodebench`（n_fail=34）与 `toolqa`（n_fail=42）样本量最充足，可直接作为分任务主结论汇报。",
        "",
        "| 任务 | n_fail | 候选集(FM/n) | 无候选抽查(FM/n) | 确认下界 | FM present 估计 [95% CI] | FM@rank1 估计 [95% CI] | 任务内漏检估计 [95% CI] |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for _, r in out_df.iterrows():
        spec_str = (
            f"{r['est_fm_task_spec_pct']:.1%} [{r['fm_task_spec_ci_lo']:.1%}, {r['fm_task_spec_ci_hi']:.1%}]"
            if pd.notna(r["est_fm_task_spec_pct"]) else "-"
        )
        md.append(
            f"| **{r['task']}** | {int(r['n_fail'])} | {int(r['cand_fm_q'])}/{int(r['n_with_cand'])} | "
            f"{int(r['samp_fm_q'])}/{int(r['samp_without_q'])} | {r['confirmed_lb_fm_pct']:.1%} ({int(r['confirmed_lb_fm'])}) | "
            f"**{r['est_fm_pooled_pct']:.1%}** [{r['fm_pooled_ci_lo']:.1%}, {r['fm_pooled_ci_hi']:.1%}] | "
            f"{r['est_r1_pooled_pct']:.1%} [{r['r1_pooled_ci_lo']:.1%}, {r['r1_pooled_ci_hi']:.1%}] | "
            f"{spec_str} |"
        )
    out_md = AUD / "validation_fm_per_task_ci.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    print(f"\nSaved: {out_csv}\nSaved: {out_md}")


if __name__ == "__main__":
    main()
