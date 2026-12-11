#!/usr/bin/env python
"""P0-3: Rigorous Alignment of FM Prevalence Definitions & Post-Family-Prior
Remaining Failures (Fixing @5 vs @10 and Pre- vs Post-Stage-1 Mismatches).

Using existing 100% human-audited validation labels (`human_labels_corrected.csv`
and `LAB105`), computes:
  1. Exact overlap between Val-200 Dense base fail@5 (n=144), Dense base fail@10,
     Dense + family_oof remaining fail@5, and Dense + family_oof remaining fail@10.
  2. Stratified FM present & FM@rank1 (+ 95% Wilson CI) strictly on:
     (A) All Val-200 Dense base fail@5 (n=144, previous un-weighted sample)
     (B) Stage-1 Rescued failures (failed Dense base@5, rescued by family_oof@10)
     (C) Post-family-prior remaining fail@5 (true Stage 2 residual @5!)
     (D) Post-family-prior remaining fail@10 (true Stage 2 residual @10!)
  3. Task-stratified population-reweighted FM estimates mapped back to full
     SRA-Bench (5,400 queries) failure distributions (matching @5->@5 and @10->@10).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Set, Tuple

import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL_DIR = BASE / "标注"
LBL_NPZ = BASE / "标注"
LAB105 = Path(r"C:\Users\22644\Desktop\skillret_标注任务_105对\标注表_105对.xlsx")
SR = Path(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight"
    r"\复现实验\SkillSight复现\third_party\SR-Agents-main"
)

sys.path.insert(0, str(AUD))
from rerank import TASKS, load_corpus, load_instances, minmax_per_row


def wilson(k: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = max(0.0, min(1.0, k / n))
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def compute_subset_fm(
    sub_df: pd.DataFrame,
    cand_q_all: Set[str],
    cand_fm_q: Set[str],
    cand_r1_q: Set[str],
    samp_q_all: Set[str],
    samp_fm_q: Set[str],
    samp_r1_q: Set[str],
    pooled_miss_fm: float,
    pooled_miss_r1: float,
    pop_fail_by_task: Dict[str, int],
) -> Tuple[pd.DataFrame, dict]:
    rows = []
    for tk in TASKS + ["ALL_unweighted"]:
        if tk == "ALL_unweighted":
            qset = set(sub_df["query_id"])
        else:
            qset = set(sub_df[sub_df["task"] == tk]["query_id"])
        n = len(qset)
        if n == 0:
            continue
        in_cand = qset & cand_q_all
        n_cand = len(in_cand)
        n_nocand = n - n_cand
        cf = len(qset & cand_fm_q)
        cr1 = len(qset & cand_r1_q)

        in_samp = qset & samp_q_all
        n_samp = len(in_samp)
        sf = len(qset & samp_fm_q)
        sr1 = len(qset & samp_r1_q)

        # Subset-specific uncandidate miss rate if enough samples, else global pooled
        sub_miss_fm = (sf / n_samp) if n_samp >= 5 else pooled_miss_fm
        sub_miss_r1 = (sr1 / n_samp) if n_samp >= 5 else pooled_miss_r1

        lb_fm = len(qset & (cand_fm_q | samp_fm_q))
        lb_r1 = len(qset & (cand_r1_q | samp_r1_q))

        est_fm = cf + n_nocand * pooled_miss_fm
        est_r1 = cr1 + n_nocand * pooled_miss_r1
        fm_lo, fm_hi = wilson(round(est_fm), n)
        r1_lo, r1_hi = wilson(round(est_r1), n)

        rows.append({
            "task": tk,
            "n_fail_sub": n,
            "n_cand": n_cand,
            "cand_fm": cf,
            "n_nocand": n_nocand,
            "samp_nocand": n_samp,
            "samp_fm": sf,
            "lb_fm_cnt": lb_fm,
            "lb_fm_pct": lb_fm / n,
            "est_fm_pct": est_fm / n,
            "fm_ci_lo": fm_lo,
            "fm_ci_hi": fm_hi,
            "est_r1_pct": est_r1 / n,
            "r1_ci_lo": r1_lo,
            "r1_ci_hi": r1_hi,
            "sub_miss_fm": sub_miss_fm,
        })

    df_out = pd.DataFrame(rows)
    # Population-reweighted estimate across tasks
    tot_pop_fail = sum(pop_fail_by_task.values())
    w_fm = 0.0
    w_r1 = 0.0
    w_lb = 0.0
    for tk in TASKS:
        sub_r = df_out[df_out["task"] == tk]
        if sub_r.empty:
            continue
        wt = pop_fail_by_task.get(tk, 0) / tot_pop_fail if tot_pop_fail > 0 else 0.0
        w_fm += wt * float(sub_r["est_fm_pct"].iloc[0])
        w_r1 += wt * float(sub_r["est_r1_pct"].iloc[0])
        w_lb += wt * float(sub_r["lb_fm_pct"].iloc[0])

    all_r = df_out[df_out["task"] == "ALL_unweighted"].iloc[0]
    summary = {
        "n_val_sub": int(all_r["n_fail_sub"]),
        "lb_unweighted": float(all_r["lb_fm_pct"]),
        "est_fm_unweighted": float(all_r["est_fm_pct"]),
        "fm_ci_lo": float(all_r["fm_ci_lo"]),
        "fm_ci_hi": float(all_r["fm_ci_hi"]),
        "est_r1_unweighted": float(all_r["est_r1_pct"]),
        "r1_ci_lo": float(all_r["r1_ci_lo"]),
        "r1_ci_hi": float(all_r["r1_ci_hi"]),
        "pop_fail_total": int(tot_pop_fail),
        "pop_fail_rate": tot_pop_fail / 5400.0,
        "lb_pop_weighted": w_lb,
        "est_fm_pop_weighted": w_fm,
        "est_r1_pop_weighted": w_r1,
        "est_fm_headroom_pp": (tot_pop_fail / 5400.0) * w_fm * 100.0,
        "est_r1_headroom_pp": (tot_pop_fail / 5400.0) * w_r1 * 100.0,
    }
    return df_out, summary


def main() -> None:
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    gold, _ = load_instances(SR)

    d = np.load(LBL_NPZ / "dense_top100_8k.npz", allow_pickle=True)
    qids = [str(q) for q in d["query_ids"]]
    tasks = np.array([str(t) for t in d["tasks"]])
    idx = d["indices"].astype(np.int32)
    raw = d["scores"].astype(np.float32)
    s_base = minmax_per_row(raw)

    oof_sfam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    s_fam_given = s_base + 1.0 * (oof_sfam[idx] == tasks[:, None]).astype(np.float32)

    # Also check predicted query task if available
    qpred_path = AUD / "_oof_pred_query_tasks_5fold.npy"
    has_qpred = qpred_path.exists()
    if has_qpred:
        oof_qpred = np.load(qpred_path, allow_pickle=True).astype(str)
        s_fam_pred = s_base + 1.0 * (oof_sfam[idx] == oof_qpred[:, None]).astype(np.float32)
    else:
        s_fam_pred = s_fam_given

    def get_fail_sets(smat: np.ndarray, k: int) -> Tuple[Set[str], Dict[str, int]]:
        order = np.argsort(-smat, axis=1)
        fset = set()
        by_t = {t: 0 for t in TASKS}
        for r, qid in enumerate(qids):
            g = gold[qid]
            top_s = {skill_ids[int(idx[r, order[r, p]])] for p in range(k)}
            if not (g & top_s):
                fset.add(qid)
                by_t[tasks[r]] += 1
        return fset, by_t

    base_f5, pop_base_f5 = get_fail_sets(s_base, 5)
    base_f10, pop_base_f10 = get_fail_sets(s_base, 10)
    fam_f5, pop_fam_f5 = get_fail_sets(s_fam_given, 5)
    fam_f10, pop_fam_f10 = get_fail_sets(s_fam_given, 10)
    famp_f10, pop_famp_f10 = get_fail_sets(s_fam_pred, 10)

    # Validation 200 annotations
    val_key = pd.read_csv(LBL_DIR / "annotation_validation_key.csv")
    val_key["query_id"] = val_key["query_id"].astype(str)
    q_agg = val_key.groupby(["query_id", "task"], as_index=False)["is_gold"].max()
    val_fail5_df = q_agg[q_agg["is_gold"] == 0].copy()
    assert len(val_fail5_df) == 144

    corr = pd.read_csv(AUD / "human_labels_corrected.csv")
    corr["query_id"] = corr["query_id"].astype(str)
    corr["h_fm"] = corr["fm"].astype(str).str.strip().str.lower()
    corr["rank_dense"] = corr["rank_dense"].astype(int)
    corr_fail = corr[corr["stratum"] == "fail"].copy()

    cand_q_all = set(corr_fail["query_id"])
    cand_fm_q = set(corr_fail[corr_fail["h_fm"] == "yes"]["query_id"])
    cand_r1_q = set(corr_fail[(corr_fail["h_fm"] == "yes") & (corr_fail["rank_dense"] == 1)]["query_id"])

    lab = pd.read_excel(LAB105)
    lab["query_id"] = lab["query_id"].astype(str)
    lab["h_fm"] = lab["fm"].astype(str).str.strip().str.lower()
    lab["rank_dense"] = lab["rank_dense"].astype(int)
    samp_q_all = set(lab["query_id"])
    samp_fm_q = set(lab[lab["h_fm"] == "yes"]["query_id"])
    samp_r1_q = set(lab[(lab["h_fm"] == "yes") & (lab["rank_dense"] == 1)]["query_id"])

    pooled_miss_fm = len(samp_fm_q) / len(samp_q_all)
    pooled_miss_r1 = len(samp_r1_q) / len(samp_q_all)

    regimes = [
        ("A_Dense_Base_fail@5 (original n=144)", val_fail5_df, pop_base_f5),
        ("B_Dense_Base_fail@10 (within val fail@5)", val_fail5_df[val_fail5_df["query_id"].isin(base_f10)], pop_base_f10),
        ("C_Stage1_Rescued (fail@5 -> hit@10 via fam)", val_fail5_df[~val_fail5_df["query_id"].isin(fam_f10)], pop_base_f5),
        ("D_PostFam_Residual_fail@5 (Stage 2 @5)", val_fail5_df[val_fail5_df["query_id"].isin(fam_f5)], pop_fam_f5),
        ("E_PostFam_Residual_fail@10 (Stage 2 @10)", val_fail5_df[val_fail5_df["query_id"].isin(fam_f10)], pop_fam_f10),
    ]

    sum_rows = []
    detail_dfs = {}
    for rname, sub_df, pop_cnts in regimes:
        ddf, sm = compute_subset_fm(
            sub_df, cand_q_all, cand_fm_q, cand_r1_q,
            samp_q_all, samp_fm_q, samp_r1_q,
            pooled_miss_fm, pooled_miss_r1, pop_cnts,
        )
        sm["regime"] = rname
        sum_rows.append(sm)
        detail_dfs[rname] = ddf

    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(AUD / "p03_fm_aligned_summary.csv", index=False, encoding="utf-8-sig")
    detail_dfs["E_PostFam_Residual_fail@10 (Stage 2 @10)"].to_csv(
        AUD / "p03_fm_post_fam_fail10_per_task.csv", index=False, encoding="utf-8-sig"
    )

    md = [
        "# P0-3：失败口径对齐与族先验后剩余失败（Stage 2）FM 重算报告",
        "",
        "> 修正原稿中“在 Dense 基线 fail@5 上标注 FM（35.5%），却直接乘以族先验后 fail@10 剩余失败率（14.7%）推算 5.2pp”的口径错位问题。",
        "> 同时区分**样本非加权比例**与**按全量 5,400 分任务失败结构回权的总体估计**。",
        "",
        "## 1. 五种严格对齐口径下的 FM 占比与全量空间对比",
        "",
        "| 失败子集口径 | Val 子集 n | 全量失败率 (N/5400) | 确认下界 (样本) | 样本分层 FM% [95% CI] | 样本 FM@r1 [95% CI] | **总体回权 FM%** | **总体一致空间 (pp)** |",
        "|---|---:|---:|---:|---|---|---:|---:|",
    ]
    for _, r in sum_df.iterrows():
        head_s = f"**{r['est_fm_headroom_pp']:.2f}pp**" if not r["regime"].startswith("C_") else "-"
        pop_s = f"{r['pop_fail_rate']:.1%} ({int(r['pop_fail_total'])})" if not r["regime"].startswith("C_") else "-"
        md.append(
            f"| `{r['regime']}` | {int(r['n_val_sub'])} | {pop_s} | {r['lb_unweighted']:.1%} | "
            f"**{r['est_fm_unweighted']:.1%}** [{r['fm_ci_lo']:.1%}, {r['fm_ci_hi']:.1%}] | "
            f"{r['est_r1_unweighted']:.1%} [{r['r1_ci_lo']:.1%}, {r['r1_ci_hi']:.1%}] | "
            f"**{r['est_fm_pop_weighted']:.1%}** | {head_s} |"
        )

    md += [
        "",
        "## 2. 严格 Stage 2 剩余失败（`PostFam_Residual_fail@10`）分任务拆解",
        "",
        "| 任务 | Val 残余 n | 全量残余 N | 候选集 (FM/n) | 无候选抽查 (FM/n) | 确认下界 | FM present [95% CI] | FM@rank1 [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    e_df = detail_dfs["E_PostFam_Residual_fail@10 (Stage 2 @10)"]
    for _, r in e_df.iterrows():
        tk = r["task"]
        pop_n = pop_fam_f10.get(tk, sum(pop_fam_f10.values()))
        md.append(
            f"| `{tk}` | {int(r['n_fail_sub'])} | {int(pop_n)} | {int(r['cand_fm'])}/{int(r['n_cand'])} | "
            f"{int(r['samp_fm'])}/{int(r['samp_nocand'])} | {r['lb_fm_pct']:.1%} ({int(r['lb_fm_cnt'])}) | "
            f"**{r['est_fm_pct']:.1%}** [{r['fm_ci_lo']:.1%}, {r['fm_ci_hi']:.1%}] | "
            f"{r['est_r1_pct']:.1%} [{r['r1_ci_lo']:.1%}, {r['r1_ci_hi']:.1%}] |"
        )

    out_md = AUD / "p03_fm_aligned_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
