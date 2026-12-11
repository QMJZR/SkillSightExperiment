#!/usr/bin/env python
"""Generate 4 publication-ready high-resolution thesis figures (PNG 300dpi + PDF vector)
directly from verified results CSVs.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Configure clean Chinese + English font stack on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
EXT = BASE / "outputs" / "external_toolret"
FIG_DIR = BASE / "docs" / "毕设正稿" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "navy": "#1B4965",
    "teal": "#2A9D8F",
    "coral": "#E76F51",
    "amber": "#E9C46A",
    "slate": "#6C757D",
    "purple": "#6A4C93",
}


def save_fig(fig, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.png & .pdf")


def fig1_failure_stage_decomposition() -> None:
    df = pd.read_csv(AUD / "failure_stage_decomposition_dense_vs_skillsight.csv")
    sub = df[df["scope"] == "all_5400"]

    layers = ["0_baseline", "1a_family_oof", "1b_family_oracle"]
    labels = ["基础检索\n(Baseline)", "+ 折外领域先验\n(5-fold OOF)", "+ 真实前缀上界\n(Oracle)"]

    d_r10 = [float(sub[(sub["retriever"] == "Dense") & (sub["layer"] == l)]["R@10"].iloc[0]) * 100 for l in layers]
    s_r10 = [float(sub[(sub["retriever"] == "SkillSight") & (sub["layer"] == l)]["R@10"].iloc[0]) * 100 for l in layers]
    d_f10 = [float(sub[(sub["retriever"] == "Dense") & (sub["layer"] == l)]["fail@10"].iloc[0]) * 100 for l in layers]
    s_f10 = [float(sub[(sub["retriever"] == "SkillSight") & (sub["layer"] == l)]["fail@10"].iloc[0]) * 100 for l in layers]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = np.arange(len(layers))
    w = 0.34

    # Left: Macro R@10
    b1 = axes[0].bar(x - w / 2, d_r10, w, label="Dense (Qwen3-0.6B)", color=PALETTE["navy"])
    b2 = axes[0].bar(x + w / 2, s_r10, w, label="SkillSight", color=PALETTE["teal"])
    axes[0].set_title("(a) 领域先验对 Macro R@10 的提升（SRA-Bench 5,400）", fontsize=11, pad=10)
    axes[0].set_ylabel("Macro R@10 (%)", fontsize=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9.5)
    axes[0].set_ylim(55, 100)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False, fontsize=9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    # Right: fail@10 reduction
    b3 = axes[1].bar(x - w / 2, d_f10, w, label="Dense fail@10", color=PALETTE["coral"])
    b4 = axes[1].bar(x + w / 2, s_f10, w, label="SkillSight fail@10", color=PALETTE["purple"])
    axes[1].set_title("(b) 第一层领域不匹配消除后的 fail@10 降幅", fontsize=11, pad=10)
    axes[1].set_ylabel("fail@10 (%)", fontsize=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9.5)
    axes[1].set_ylim(0, 33)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, fontsize=9)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "fig1_failure_stage_decomposition")


def fig2_rerank_ablation_and_fper() -> None:
    df = pd.read_csv(AUD / "rerank_eval_all.csv")
    sub = df[df["split"] == "full_5400"]

    def pick(ret: str, prefix: str) -> pd.Series:
        return sub[(sub["retriever"] == ret) & (sub["variant"].str.startswith(prefix))].iloc[0]

    # Add P3-1 func_v3 bar on Dense (from sra5400_o1_rerank_eval.csv)
    p3_df = pd.read_csv(AUD / "sra5400_o1_rerank_eval.csv")
    d_v3 = p3_df[(p3_df["retriever"] == "Dense") & (p3_df["split"] == "full_5400") & (p3_df["variant"].str.startswith("4_fam+func_v3"))].iloc[0]

    items_d = [
        ("Base", pick("Dense", "0_base")),
        ("+Lex", pick("Dense", "1_base+lex")),
        ("+Func_v2", pick("Dense", "4_base+func")),
        ("RRF(4路)", pick("Dense", "10_rrf_4signal")),
        ("+Fam(OOF)", pick("Dense", "6_base+family_oof")),
        ("Linear v2", pick("Dense", "8_linear_full")),
        ("+Func_v3\n(O(1)画像)", d_v3),
    ]
    items_s = [
        ("Base", pick("SkillSight", "0_base")),
        ("+Func_v2", pick("SkillSight", "4_base+func")),
        ("RRF(4路)", pick("SkillSight", "10_rrf_4signal")),
        ("+Fam(OOF)", pick("SkillSight", "6_base+family_oof")),
        ("+Fam+Func", pick("SkillSight", "7c_base+family_oof+func_v2")),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Left: Dense ablation R@10 & R@1
    xl = np.arange(len(items_d))
    w = 0.36
    r10_d = [float(r["R@10"]) * 100 for _, r in items_d]
    r1_d = [float(r["R@1"]) * 100 for _, r in items_d]
    b1 = axes[0].bar(xl - w / 2, r10_d, w, label="Macro R@10", color=PALETTE["navy"])
    b2 = axes[0].bar(xl + w / 2, r1_d, w, label="Macro R@1", color=PALETTE["teal"])
    axes[0].set_title("(a) Dense 多信号消融与无参 RRF 对照（5,400）", fontsize=11, pad=10)
    axes[0].set_ylabel("Macro Recall (%)", fontsize=10)
    axes[0].set_xticks(xl)
    axes[0].set_xticklabels([k for k, _ in items_d], fontsize=8.8)
    axes[0].set_ylim(35, 88)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False, fontsize=9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8)

    # Right: FPER reduction (Dense & SkillSight: Base vs +Fam(OOF) vs +Fam+Func_v2)
    cats = ["Dense\n(n=17)", "SkillSight\n(n=16)"]
    fper_base = [float(pick("Dense", "0_base")["FPER"]) * 100, float(pick("SkillSight", "0_base")["FPER"]) * 100]
    fper_fam = [float(pick("Dense", "6_base+family_oof")["FPER"]) * 100, float(pick("SkillSight", "6_base+family_oof")["FPER"]) * 100]
    fper_full = [float(pick("Dense", "8_linear_full")["FPER"]) * 100, float(pick("SkillSight", "7c_base+family_oof+func_v2")["FPER"]) * 100]

    xr = np.arange(len(cats))
    w2 = 0.24
    c1 = axes[1].bar(xr - w2, fper_base, w2, label="Base", color=PALETTE["slate"])
    c2 = axes[1].bar(xr, fper_fam, w2, label="+领域特征 (OOF)", color=PALETTE["amber"])
    c3 = axes[1].bar(xr + w2, fper_full, w2, label="+领域+功能感知 (func_v2)", color=PALETTE["coral"])
    axes[1].set_title("(b) 功能成对排序错误率 FPER 降幅（越低越好）", fontsize=11, pad=10)
    axes[1].set_ylabel("FPER (%)", fontsize=10)
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels(cats, fontsize=9.5)
    axes[1].set_ylim(0, 23)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, fontsize=8.8)
    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "fig2_rerank_ablation_and_fper")


def fig3_bigcode_granularity_evolution() -> None:
    pred_df = pd.read_csv(AUD / "bc_pred_api_all_rerank.csv")
    ora_df = pd.read_csv(AUD / "ast_api_oracle_rerank.csv")

    # Panel A: Gold vs FM coverage gap across granularities
    grans = ["模块级匹配\n(旧负结果)", "推理期 LLM 函数级\n(glm-5.3-flash)", "AST 答案代码\n(Oracle 上界)"]
    gold_vals = [0.501, 0.539, 0.560]
    fm_vals = [0.318, 0.273, 0.260]
    gaps = [g - f for g, f in zip(gold_vals, fm_vals)]

    # Panel B: Incremental gain ABOVE family_oof on BigCodeBench (n=1,140)
    d_fam_r5 = float(pred_df[(pred_df["retriever"] == "Dense") & (pred_df["variant"] == "1_family_oof")]["R@5"].iloc[0])
    d_pred_r5 = float(pred_df[(pred_df["retriever"] == "Dense") & (pred_df["variant"] == "6_fam+pred_text(w=0.5)")]["R@5"].iloc[0])
    d_ora_r5 = float(ora_df[(ora_df["retriever"] == "Dense") & (ora_df["variant"] == "8_fam+ast_idf(w=1.0)")]["R@5"].iloc[0])

    s_fam_r10 = float(pred_df[(pred_df["retriever"] == "SkillSight") & (pred_df["variant"] == "1_family_oof")]["R@10"].iloc[0])
    s_pred_r10 = float(pred_df[(pred_df["retriever"] == "SkillSight") & (pred_df["variant"] == "6_fam+pred_text(w=0.5)")]["R@10"].iloc[0])
    s_ora_r10 = float(ora_df[(ora_df["retriever"] == "SkillSight") & (ora_df["variant"] == "4_fam+ast_cov(w=0.5)")]["R@10"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    x = np.arange(len(grans))
    w = 0.34

    b1 = axes[0].bar(x - w / 2, gold_vals, w, label="Gold 覆盖均值", color=PALETTE["teal"])
    b2 = axes[0].bar(x + w / 2, fm_vals, w, label="FM 覆盖均值", color=PALETTE["coral"])
    axes[0].set_title("(a) BigCodeBench API 粒度演化：Gold vs FM 分离度", fontsize=11, pad=10)
    axes[0].set_ylabel("API 覆盖度均值", fontsize=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(grans, fontsize=9)
    axes[0].set_ylim(0, 0.72)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False, fontsize=9)
    for i, g in enumerate(gaps):
        axes[0].text(x[i], max(gold_vals[i], fm_vals[i]) + 0.04, f"Δ=+{g:.3f}", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["navy"])

    # Panel B
    labels_b = ["可执行性过滤\n(被族先验覆盖)", "推理期函数级 API\n(无泄漏)", "AST 答案上界\n(Oracle)"]
    xb = np.arange(len(labels_b))
    dense_deltas = [0.0, (d_pred_r5 - d_fam_r5) * 100, (d_ora_r5 - d_fam_r5) * 100]
    ss_deltas = [0.0, (s_pred_r10 - s_fam_r10) * 100, (s_ora_r10 - s_fam_r10) * 100]

    c1 = axes[1].bar(xb - w / 2, dense_deltas, w, label="Dense ΔR@5 (vs fam)", color=PALETTE["navy"])
    c2 = axes[1].bar(xb + w / 2, ss_deltas, w, label="SkillSight ΔR@10 (vs fam)", color=PALETTE["purple"])
    axes[1].set_title("(b) 叠加族先验之后的净增益（BigCodeBench 1,140）", fontsize=11, pad=10)
    axes[1].set_ylabel("相对 family_oof 的增量 (pp)", fontsize=10)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(labels_b, fontsize=9)
    axes[1].set_ylim(0, 5.2)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, fontsize=9)
    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"+{h:.2f}pp", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "fig3_bigcode_granularity_evolution")


def fig4_toolret_external_boundary() -> None:
    s1_t = pd.read_csv(EXT / "external_toolret_stage1.csv")
    s1_q = pd.read_csv(EXT / "external_toolret_qwen3_stage1.csv")
    s2_q = pd.read_csv(EXT / "external_toolret_qwen3_stage2_slot.csv")

    regimes = ["Regime A: 干净池\n(0% web, 3,794 工具)", "Regime B: Web 污染池\n(90.8% web, 41,086 工具)"]
    r_keys = ["RegimeA_CleanCode", "RegimeB_WebPolluted"]

    q_base_r10 = [float(s1_q[(s1_q["regime"] == k) & (s1_q["layer"] == "0_qwen3_dense")]["R@10"].iloc[0]) * 100 for k in r_keys]
    q_fam_r10 = [float(s1_q[(s1_q["regime"] == k) & (s1_q["layer"] == "1_family_oof")]["R@10"].iloc[0]) * 100 for k in r_keys]

    t_st1_d = [
        (float(s1_t[(s1_t["regime"] == k) & (s1_t["layer"] == "1a_family_oof")]["R@10"].iloc[0])
         - float(s1_t[(s1_t["regime"] == k) & (s1_t["layer"] == "0_base_tfidf")]["R@10"].iloc[0])) * 100
        for k in r_keys
    ]
    q_st1_d = [q_fam_r10[i] - q_base_r10[i] for i in range(2)]
    q_st2_r5_d = [
        (float(s2_q[(s2_q["regime"] == k) & (s2_q["layer"] == "3_fam+slot(w=1.0)")]["R@5"].iloc[0])
         - float(s2_q[(s2_q["regime"] == k) & (s2_q["layer"] == "1_family_oof")]["R@5"].iloc[0])) * 100
        for k in r_keys
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    x = np.arange(len(regimes))
    w = 0.34

    b1 = axes[0].bar(x - w / 2, q_base_r10, w, label="Base (Qwen3-0.6B)", color=PALETTE["slate"])
    b2 = axes[0].bar(x + w / 2, q_fam_r10, w, label="+领域先验 (OOF)", color=PALETTE["navy"])
    axes[0].set_title("(a) ToolRet 全量 1,252 条：同款 Qwen3-0.6B Stage 1", fontsize=11, pad=10)
    axes[0].set_ylabel("Macro R@10 (%)", fontsize=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(regimes, fontsize=9)
    axes[0].set_ylim(45, 80)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False, fontsize=9)
    for i in range(2):
        axes[0].text(x[i] - w / 2, q_base_r10[i] + 0.8, f"{q_base_r10[i]:.1f}", ha="center", fontsize=8.5)
        axes[0].text(x[i] + w / 2, q_fam_r10[i] + 0.8, f"{q_fam_r10[i]:.1f}\n(+{q_st1_d[i]:.1f}pp)", ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["navy"])

    w3 = 0.25
    c1 = axes[1].bar(x - w3, t_st1_d, w3, label="TF-IDF Stage 1 ΔR@10", color=PALETTE["amber"])
    c2 = axes[1].bar(x, q_st1_d, w3, label="Qwen3 Stage 1 ΔR@10", color=PALETTE["navy"])
    c3 = axes[1].bar(x + w3, q_st2_r5_d, w3, label="Qwen3 Stage 2 槽重排 ΔR@5", color=PALETTE["teal"])
    axes[1].set_title("(b) 生态迁移规律：污染放大 Stage 1，干净池凸显 Stage 2", fontsize=11, pad=10)
    axes[1].set_ylabel("净增量 (pp)", fontsize=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(regimes, fontsize=9)
    axes[1].set_ylim(0, 19)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, fontsize=8.5)
    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"+{h:.1f}", ha="center", va="bottom", fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, "fig4_toolret_external_boundary")


def fig5_pareto_and_sensitivity() -> None:
    ce_df = pd.read_csv(AUD / "ce_distill_eval_summary.csv")
    sens_df = pd.read_csv(AUD / "sensitivity_grid_holdout5200.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # Panel A: 4-tier Pareto on SkillSight Holdout-600
    sub_h = ce_df[(ce_df["retriever"] == "SkillSight") & (ce_df["split"] == "Holdout_600")]
    r10_fam = float(sub_h[sub_h["config"] == "1_family_oof"]["R@10"].iloc[0]) * 100
    r10_zs = float(sub_h[sub_h["config"] == "3_fam+bge_zeroshot(w=0.5)"]["R@10"].iloc[0]) * 100
    r10_dist = float(sub_h[sub_h["config"] == "5_fam+bge_distilled(w=0.5)"]["R@10"].iloc[0]) * 100
    r10_o1 = 90.82  # From P2-3 Holdout-600 SkillSight O(1)

    methods = [
        "Family Prior\n基线 (0 LLM)",
        "零样本 CE\nbge-base (0 LLM)",
        "蒸馏功能 CE\nbge-base (0 LLM)",
        "O(1) 查询画像\nfunc_v3 (1 LLM)",
    ]
    vals = [r10_fam, r10_zs, r10_dist, r10_o1]
    colors = [PALETTE["slate"], PALETTE["coral"], PALETTE["teal"], PALETTE["navy"]]
    x = np.arange(len(methods))
    bars = axes[0].bar(x, vals, width=0.52, color=colors)
    axes[0].set_title("(a) SkillSight 严格未见 Holdout-600：零 LLM 蒸馏逼近教师上界", fontsize=10.5, pad=10)
    axes[0].set_ylabel("Macro R@10 (%)", fontsize=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, fontsize=8.5)
    axes[0].set_ylim(85.0, 92.2)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars, vals):
        delta = v - r10_fam
        lbl = f"{v:.2f}%" if abs(delta) < 1e-4 else f"{v:.2f}%\n({delta:+.2f}pp)"
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.15, lbl, ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Panel B: 7x7 Hyperparameter sensitivity heatmap (SkillSight Holdout 5,200)
    ss_s = sens_df[sens_df["retriever"] == "SkillSight"]
    piv = ss_s.pivot(index="w_fam", columns="w_func", values="R@10") * 100
    im = axes[1].imshow(piv.values, cmap="YlGnBu", aspect="auto", vmin=86.5, vmax=93.4)
    axes[1].set_title("(b) SkillSight Holdout-5,200 权重灵敏度（宽平台极差仅 0.85pp）", fontsize=10.5, pad=10)
    axes[1].set_xticks(np.arange(len(piv.columns)))
    axes[1].set_xticklabels([f"{c:.1f}" for c in piv.columns], fontsize=8.8)
    axes[1].set_yticks(np.arange(len(piv.index)))
    axes[1].set_yticklabels([f"{r:.2f}" for r in piv.index], fontsize=8.8)
    axes[1].set_xlabel("功能感知权重 w_func", fontsize=9.5)
    axes[1].set_ylabel("领域先验权重 w_fam", fontsize=9.5)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            tc = "white" if v > 90.8 else "black"
            axes[1].text(j, i, f"{v:.1f}", ha="center", va="center", color=tc, fontsize=7.8)
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Macro R@10 (%)", fontsize=9)

    fig.tight_layout()
    save_fig(fig, "fig5_pareto_and_sensitivity")


def main() -> None:
    print("Generating 5 publication-ready thesis figures...")
    fig1_failure_stage_decomposition()
    fig2_rerank_ablation_and_fper()
    fig3_bigcode_granularity_evolution()
    fig4_toolret_external_boundary()
    fig5_pareto_and_sensitivity()
    print(f"All figures saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()
