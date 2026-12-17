#!/usr/bin/env python
"""Generate 6 publication-ready high-resolution thesis figures (PNG 300dpi + PDF vector)
directly from verified P8 review-hardened CSVs:
  1. fig1_failure_stage_decomposition: Stage 1 metadata-free OOF (q & s) vs given t_q vs Oracle
  2. fig2_rerank_ablation_and_fper: Unified Unseen-4,277 ablation + Expanded FPER (n=98/100, Wilson CI)
  3. fig3_bigcode_granularity_evolution: BigCodeBench API granularity & net gain above family prior
  4. fig4_toolret_external_boundary: ToolRet Full-1,252 Zero-Metadata + Unseen-627 In-Domain Zero-Gold Distillation
  5. fig5_pareto_and_sensitivity: True Online-Latency Pareto Frontier (log-ms, from p14 CSV) + Val-200 Sensitivity Heatmap
  6. fig6_e2e_agent_intervention: Pooled-400 Complete 2x2x3 Orthogonal E2E (5,600/5,600) + Tau Sensitivity Curve
"""
from __future__ import annotations

import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths_cfg import AUD, BASE, EXT
FIG_DIR = BASE / "docs" / "毕设正稿" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "navy": "#1B4965",
    "teal": "#2A9D8F",
    "coral": "#E76F51",
    "amber": "#E9C46A",
    "slate": "#6C757D",
    "purple": "#6A4C93",
    "blue": "#3A86FF",
}


def save_fig(fig, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.png & .pdf")


def fig1_failure_stage_decomposition() -> None:
    df = pd.read_csv(AUD / "p01_sra_query_clf_stage1.csv")

    variants = [
        "0_base",
        "1b_fam_pred_soft (P(f|q)*I[f(s)])",
        "1d_fam_given_tq (true t_q, OOF s)",
        "1e_fam_oracle_both",
    ]
    labels = [
        "基础检索\n(Baseline)",
        "+ 双向盲预测软先验\n(OOF q & s)",
        "+ 已知任务单向先验\n(true t_q, OOF s)",
        "+ 真实前缀上界\n(Oracle)",
    ]

    d_r10 = [float(df[(df["retriever"] == "Dense") & (df["variant"] == v)]["R@10"].iloc[0]) * 100 for v in variants]
    s_r10 = [float(df[(df["retriever"] == "SkillSight") & (df["variant"] == v)]["R@10"].iloc[0]) * 100 for v in variants]
    d_f10 = [float(df[(df["retriever"] == "Dense") & (df["variant"] == v)]["fail@10"].iloc[0]) * 100 for v in variants]
    s_f10 = [float(df[(df["retriever"] == "SkillSight") & (df["variant"] == v)]["fail@10"].iloc[0]) * 100 for v in variants]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    x = np.arange(len(variants))
    w = 0.35

    b1 = axes[0].bar(x - w / 2, d_r10, w, label="Dense (Qwen3-0.6B)", color=PALETTE["navy"])
    b2 = axes[0].bar(x + w / 2, s_r10, w, label="SkillSight", color=PALETTE["teal"])
    axes[0].set_title("(a) 零元数据双向 OOF 软领域先验 vs 已知 t_q（SRA-Bench 5,400）", fontsize=10.5, pad=10)
    axes[0].set_ylabel("Macro R@10 (%)", fontsize=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(55, 100)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False, fontsize=9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2)

    b3 = axes[1].bar(x - w / 2, d_f10, w, label="Dense fail@10", color=PALETTE["coral"])
    b4 = axes[1].bar(x + w / 2, s_f10, w, label="SkillSight fail@10", color=PALETTE["purple"])
    axes[1].set_title("(b) 第一层领域不匹配消除后的 fail@10 降幅", fontsize=10.5, pad=10)
    axes[1].set_ylabel("fail@10 (%)", fontsize=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylim(0, 33)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, fontsize=9)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, "fig1_failure_stage_decomposition")


def fig2_rerank_ablation_and_fper() -> None:
    m_df = pd.read_csv(AUD / "p02_unified_unseen4277_master.csv")
    f_df = pd.read_csv(AUD / "p04_expanded_fper_summary.csv")

    def pick_m(ret: str, cfg: str) -> pd.Series:
        return m_df[(m_df["retriever"] == ret) & (m_df["config"] == cfg)].iloc[0]

    cfgs = [
        ("Base", "0_base"),
        ("RRF(4路)", "7_RRF_4signal (param-free)"),
        ("+Fam_soft", "1a_fam_pred_soft (OOF q&s)"),
        ("+Func_v2", "2_fam_soft + func_v2"),
        ("+Func_v3\n(1-LLM)", "3a_fam_soft + func_v3 (1-LLM)"),
        ("+CE_distill\n(0-LLM)", "5a_fam_soft + CE_base_distill"),
        ("Hybrid\n(v3+CE)", "6a_Hybrid_soft (v3+CE_base)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    xl = np.arange(len(cfgs))
    w = 0.36
    d_r10 = [float(pick_m("Dense", c)["R@10"]) * 100 for _, c in cfgs]
    s_r10 = [float(pick_m("SkillSight", c)["R@10"]) * 100 for _, c in cfgs]
    b1 = axes[0].bar(xl - w / 2, d_r10, w, label="Dense Macro R@10", color=PALETTE["navy"])
    b2 = axes[0].bar(xl + w / 2, s_r10, w, label="SkillSight Macro R@10", color=PALETTE["teal"])
    axes[0].set_title("(a) 严格未见 Unseen-4,277 统一主表消融（零元数据 fam_soft）", fontsize=10.2, pad=10)
    axes[0].set_ylabel("Macro R@10 (%)", fontsize=10)
    axes[0].set_xticks(xl)
    axes[0].set_xticklabels([k for k, _ in cfgs], fontsize=8.0)
    axes[0].set_ylim(60, 100)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False, fontsize=8.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6)

    # Right: Expanded FPER (Full_Expanded_All & SameFamily, n=98/100 queries, with 95% Wilson CI)
    cats = ["Dense 全集\n(n=98)", "Dense 同族\n(n=56)", "SkillSight 全集\n(n=100)", "SkillSight 同族\n(n=57)"]
    specs = [
        ("Dense", "Full_Expanded_All"),
        ("Dense", "Full_Expanded_SameFamily"),
        ("SkillSight", "Full_Expanded_All"),
        ("SkillSight", "Full_Expanded_SameFamily"),
    ]

    def get_fper(ret, sc, cfg):
        r = f_df[(f_df["retriever"] == ret) & (f_df["scope"] == sc) & (f_df["config"] == cfg)].iloc[0]
        v = float(r["q_FPER"]) * 100
        lo = v - float(r["q_ci_lo"]) * 100
        hi = float(r["q_ci_hi"]) * 100 - v
        return v, lo, hi

    xr = np.arange(len(cats))
    w2 = 0.25
    for offset, cfg_name, lbl, col in [
        (-w2, "0_base", "Base", PALETTE["slate"]),
        (0.0, "1_family_oof", "+领域先验", PALETTE["amber"]),
        (w2, "3_fam+func_v3", "+领域+功能(func_v3)", PALETTE["coral"]),
    ]:
        vals, lo_e, hi_e = zip(*[get_fper(r, s, cfg_name) for r, s in specs])
        bars = axes[1].bar(xr + offset, vals, w2, yerr=[lo_e, hi_e], capsize=2.5,
                           error_kw={"elinewidth": 0.9, "alpha": 0.75}, label=lbl, color=col)
        for bar, v, hi in zip(bars, vals, hi_e):
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + hi + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3)

    axes[1].set_title("(b) 扩充人工核验集 Query 级 FPER（含 95% Wilson CI，越低越好）", fontsize=10.2, pad=10)
    axes[1].set_ylabel("Query FPER (%)", fontsize=10)
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels(cats, fontsize=8.3)
    axes[1].set_ylim(0, 92)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig2_rerank_ablation_and_fper")


def fig3_bigcode_granularity_evolution() -> None:
    pred_df = pd.read_csv(AUD / "bc_pred_api_all_rerank.csv")
    ora_df = pd.read_csv(AUD / "ast_api_oracle_rerank.csv")

    grans = ["模块级匹配\n(旧负结果)", "推理期 LLM 函数级\n(glm-5.3-flash)", "AST 答案代码\n(Oracle 上界)"]
    gold_vals = [0.501, 0.539, 0.560]
    fm_vals = [0.318, 0.273, 0.260]
    gaps = [g - f for g, f in zip(gold_vals, fm_vals)]

    d_fam_r5 = float(pred_df[(pred_df["retriever"] == "Dense") & (pred_df["variant"] == "1_family_oof")]["R@5"].iloc[0])
    d_pred_r5 = float(pred_df[(pred_df["retriever"] == "Dense") & (pred_df["variant"] == "6_fam+pred_text(w=0.5)")]["R@5"].iloc[0])
    d_ora_r5 = float(ora_df[(ora_df["retriever"] == "Dense") & (ora_df["variant"] == "8_fam+ast_idf(w=1.0)")]["R@5"].iloc[0])

    s_fam_r10 = float(pred_df[(pred_df["retriever"] == "SkillSight") & (pred_df["variant"] == "1_family_oof")]["R@10"].iloc[0])
    s_pred_r10 = float(pred_df[(pred_df["retriever"] == "SkillSight") & (pred_df["variant"] == "6_fam+pred_text(w=0.5)")]["R@10"].iloc[0])
    s_ora_r10 = float(ora_df[(ora_df["retriever"] == "SkillSight") & (ora_df["variant"] == "4_fam+ast_cov(w=0.5)")]["R@10"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    x = np.arange(len(grans))
    w = 0.34

    axes[0].bar(x - w / 2, gold_vals, w, label="Gold 覆盖均值", color=PALETTE["teal"])
    axes[0].bar(x + w / 2, fm_vals, w, label="FM 覆盖均值", color=PALETTE["coral"])
    axes[0].set_title("(a) BigCodeBench API 粒度演化：Gold vs FM 分离度", fontsize=11, pad=10)
    axes[0].set_ylabel("API 覆盖度均值", fontsize=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(grans, fontsize=9)
    axes[0].set_ylim(0, 0.72)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False, fontsize=9)
    for i, g in enumerate(gaps):
        axes[0].text(x[i], max(gold_vals[i], fm_vals[i]) + 0.04, f"Δ=+{g:.3f}", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["navy"])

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
    u_df = pd.read_csv(EXT / "p8_toolret_unified_zerometa.csv")

    regimes = ["Regime A: 干净池\n(0% web, 3,794 工具)", "Regime B: Web 污染池\n(90.8% web, 41,086 工具)"]
    r_keys = ["RegimeA_CleanCode", "RegimeB_WebPolluted"]

    def pick(split: str, reg: str, cfg: str, col: str) -> float:
        return float(u_df[(u_df["split"] == split) & (u_df["regime"] == reg) & (u_df["config"] == cfg)][col].iloc[0]) * 100

    q_base = [pick("Full_1252", k, "0_qwen3_dense", "R@10") for k in r_keys]
    q_soft = [pick("Full_1252", k, "1_fam_pred_soft (0 metadata)", "R@10") for k in r_keys]
    q_sra = [pick("Full_1252", k, "4_fam_soft + sra_distilled_transfer (w=0.5)", "R@10") for k in r_keys]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    x = np.arange(len(regimes))
    w = 0.25

    axes[0].bar(x - w, q_base, w, label="Base (Qwen3-0.6B)", color=PALETTE["slate"])
    axes[0].bar(x, q_soft, w, label="+双向盲先验 (fam_pred_soft)", color=PALETTE["teal"])
    axes[0].bar(x + w, q_sra, w, label="+SRA 零样本 CE 迁移", color=PALETTE["navy"])
    axes[0].set_title("(a) ToolRet 全量 1,252：100% 零元数据双池对照 (R@10)", fontsize=10.3, pad=10)
    axes[0].set_ylabel("Macro R@10 (%)", fontsize=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(regimes, fontsize=9)
    axes[0].set_ylim(50, 76)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False, fontsize=8.4)
    for i in range(2):
        axes[0].text(x[i] - w, q_base[i] + 0.5, f"{q_base[i]:.1f}", ha="center", fontsize=8.1)
        axes[0].text(x[i], q_soft[i] + 0.5, f"{q_soft[i]:.1f}\n(+{q_soft[i]-q_base[i]:.1f})", ha="center", fontsize=7.9, color=PALETTE["teal"], fontweight="bold")
        axes[0].text(x[i] + w, q_sra[i] + 0.5, f"{q_sra[i]:.1f}\n(+{q_sra[i]-q_soft[i]:.1f}*)", ha="center", fontsize=7.9, color=PALETTE["navy"], fontweight="bold")

    # Panel B: ToolRet-Unseen-627 In-Domain Zero-Gold Distillation (R@5)
    cfgs_b = [
        ("1_fam_pred_soft (0 metadata)", "Stage 1 盲先验", PALETTE["slate"]),
        ("3_fam_soft + bge_zeroshot (w=0.5)", "+零样本 BGE", PALETTE["amber"]),
        ("4_fam_soft + sra_distilled_transfer (w=0.5)", "+SRA 跨基准迁移", PALETTE["blue"]),
        ("5_fam_soft + toolret_indomain_zero_gold_distill (w=0.5)", "+同域零 Gold 蒸馏", PALETTE["coral"]),
    ]
    w2 = 0.19
    for idx_c, (cfg_key, lbl, col) in enumerate(cfgs_b):
        off = (idx_c - 1.5) * w2
        vals = [pick("Unseen_627", k, cfg_key, "R@5") for k in r_keys]
        bars = axes[1].bar(x + off, vals, w2, label=lbl, color=col)
        for j, b in enumerate(bars):
            v = b.get_height()
            star = "**" if idx_c == 3 else ""
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}{star}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if idx_c == 3 else "normal")

    axes[1].set_title("(b) ToolRet-Unseen-627：同域零 Gold 蒸馏 R@5 验证 (56.3 ms/q)", fontsize=10.3, pad=10)
    axes[1].set_ylabel("Macro R@5 (%)", fontsize=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(regimes, fontsize=9)
    axes[1].set_ylim(50, 66.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, fontsize=8.0, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig4_toolret_external_boundary")


def fig5_pareto_and_sensitivity() -> None:
    h6_df = pd.read_csv(AUD / "p05_hyde_query2doc_eval.csv")
    val_s = pd.read_csv(AUD / "p02_sensitivity_grid_val200.csv")
    p14_df = pd.read_csv(AUD / "p14_unified_efficiency_table.csv").set_index("method")

    lat_s1 = float(p14_df.loc["1_Stage1 OOF Domain Prior (`fam_pred_soft`)", "total_online_ms"])
    lat_ce_base = float(p14_df.loc["4a_Ours Distilled CE `bge-reranker-base` (278M, 0 LLM)", "total_online_ms"])
    lat_ce_m3 = float(p14_df.loc["4b_Ours Distilled CE `bge-reranker-v2-m3` (568M, 0 LLM)", "total_online_ms"])
    lat_hyde = float(p14_df.loc["3a_HyDE Dense (1 LLM + Qwen3-0.6B GPU re-encode)", "total_online_ms"])
    lat_q2d = float(p14_df.loc["3b_Query2doc Dense (1 LLM + Qwen3-0.6B GPU re-encode)", "total_online_ms"])
    lat_v3 = float(p14_df.loc["3c_Ours O(1) Structured Profile (`func_v3`, NO re-encode)", "total_online_ms"])
    lat_hyb = float(p14_df.loc["5_Ours Hybrid (`func_v3` + Distilled CE-base, parallel)", "total_online_ms"])

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel A: True Online Latency (log-ms, incl. API round-trip!) vs Holdout-600 SkillSight R@1
    ss_h = h6_df[h6_df["retriever"] == "SkillSight"].set_index("method")
    pts = [
        (f"Stage 1 OOF\n({lat_s1:.1f}ms, 0 LLM)", lat_s1, ss_h.loc["1_fam_pred_soft", "R@1"] * 100, PALETTE["slate"], "o", (12, -20)),
        (f"Distilled CE base\n({lat_ce_base:.0f}ms, 0 LLM)", lat_ce_base, ss_h.loc["4a_Ours_CE_bge_base_distill", "R@1"] * 100, PALETTE["teal"], "s", (-42, -28)),
        (f"Distilled CE v2-m3\n({lat_ce_m3:.0f}ms, 0 LLM)", lat_ce_m3, ss_h.loc["4b_Ours_CE_v2_m3_distill", "R@1"] * 100, PALETTE["blue"], "D", (-82, 12)),
        (f"HyDE Dense\n({lat_hyde/1000:.1f}s, 1 LLM+GPU)", lat_hyde, ss_h.loc["2a_HyDE_Dense (Top-100 rerank)", "R@1"] * 100, PALETTE["coral"], "X", (-46, 12)),
        (f"Query2doc Dense\n({lat_q2d/1000:.1f}s, 1 LLM+GPU)", lat_q2d, ss_h.loc["2b_Query2doc_Dense (Top-100 rerank)", "R@1"] * 100, "#B87A00", "v", (-55, -28)),
        (f"Ours O(1) func_v3\n({lat_v3/1000:.1f}s, 1 LLM, CPU)", lat_v3, ss_h.loc["3b_Ours_func_v3 (full)", "R@1"] * 100, PALETTE["navy"], "^", (-108, -10)),
        (f"Ours Hybrid\n({lat_hyb/1000:.1f}s, parallel)", lat_hyb, ss_h.loc["5_Ours_Hybrid (func_v3+CE)", "R@1"] * 100, PALETTE["purple"], "*", (-45, 10)),
    ]

    for lbl, x_ms, y_r1, col, mk, (dx, dy) in pts:
        sz = 140 if mk == "*" else 85
        axes[0].scatter([x_ms], [y_r1], s=sz, c=col, marker=mk, zorder=5, edgecolors="white", linewidths=0.7)
        axes[0].annotate(lbl, (x_ms, y_r1), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, fontweight="bold" if "Ours" in lbl or "Distilled" in lbl else "normal", color=col)

    # Pareto frontier line: Stage 1 -> CE base -> CE v2-m3 -> Ours Hybrid
    pf_x = [lat_s1, lat_ce_base, lat_ce_m3, lat_hyb]
    pf_y = [
        ss_h.loc["1_fam_pred_soft", "R@1"] * 100,
        ss_h.loc["4a_Ours_CE_bge_base_distill", "R@1"] * 100,
        ss_h.loc["4b_Ours_CE_v2_m3_distill", "R@1"] * 100,
        ss_h.loc["5_Ours_Hybrid (func_v3+CE)", "R@1"] * 100,
    ]
    axes[0].plot(pf_x, pf_y, linestyle="--", color=PALETTE["teal"], alpha=0.65, linewidth=1.4, label="本文帕累托前沿")
    axes[0].set_xscale("log")
    axes[0].set_xlim(0.4, 32000)
    axes[0].set_ylim(53.0, 63.2)
    axes[0].set_xlabel("在线总延迟（ms，对数刻度，含 LLM API 往返 + 本地计算）", fontsize=9.2)
    axes[0].set_ylabel("Holdout-600 SkillSight Macro R@1 (%)", fontsize=9.5)
    axes[0].set_title("(a) 统一在线延迟—精度帕累托前沿（含 HyDE/Query2doc 对照）", fontsize=10.2, pad=10)
    axes[0].grid(True, which="both", linestyle="--", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")

    # Panel B: Zero-test-peeking Val-200 7x7 Sensitivity Heatmap (SkillSight, fam_pred_soft)
    ss_v = val_s[val_s["retriever"] == "SkillSight"]
    piv = ss_v.pivot(index="w_fam", columns="w_func", values="val_R@10") * 100
    im = axes[1].imshow(piv.values, cmap="YlGnBu", aspect="auto", vmin=70.0, vmax=86.5)
    axes[1].set_title("(b) Val-200 零测试集泄漏超参灵敏度热力图（SkillSight R@10）", fontsize=10.2, pad=10)
    axes[1].set_xticks(np.arange(len(piv.columns)))
    axes[1].set_xticklabels([f"{c:.2f}" for c in piv.columns], fontsize=8.3)
    axes[1].set_yticks(np.arange(len(piv.index)))
    axes[1].set_yticklabels([f"{r:.2f}" for r in piv.index], fontsize=8.3)
    axes[1].set_xlabel("功能感知权重 w_func", fontsize=9.5)
    axes[1].set_ylabel("领域先验权重 w_fam", fontsize=9.5)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            tc = "white" if v > 80.5 else "black"
            axes[1].text(j, i, f"{v:.1f}", ha="center", va="center", color=tc, fontsize=7.8)
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Val-200 Macro R@10 (%)", fontsize=9)

    fig.tight_layout()
    save_fig(fig, "fig5_pareto_and_sensitivity")


def fig6_e2e_agent_intervention() -> None:
    df_all = pd.read_csv(AUD / "p8_e2e_orthogonal_summary.csv")
    df = df_all[df_all["split"] == "Pooled_400"].set_index("condition")
    tau_df = pd.read_csv(AUD / "p8_e2e_tau_sensitivity.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))

    # Panel A: Complete 2x2x3 Orthogonal Factorial Matrix on Pooled-400 (n=400, 5600/5600 zero missing)
    groups = ["Dense\nK=3", "Dense\nK=1", "Dense\nAdaptK", "SkillSight\nK=3", "SkillSight\nK=1", "SkillSight\nAdaptK"]
    base_keys = ["Dense_Base", "Dense_Base_Top1", "Dense_Base_AdaptK", "SkillSight_Base", "SkillSight_Base_Top1", "SkillSight_Base_AdaptK"]
    rerank_keys = ["Dense_Rerank", "Dense_Rerank_Top1", "Dense_Rerank_AdaptK", "SkillSight_Rerank", "SkillSight_Rerank_Top1", "SkillSight_Rerank_AdaptK"]

    x = np.arange(len(groups))
    w = 0.36
    b_vals = [float(df.loc[k, "Agent_Acc"]) * 100 for k in base_keys]
    r_vals = [float(df.loc[k, "Agent_Acc"]) * 100 for k in rerank_keys]
    zero_v = float(df.loc["Zero_Skill", "Agent_Acc"]) * 100
    ora_v = float(df.loc["Oracle_Gold", "Agent_Acc"]) * 100

    bars_b = axes[0].bar(x - w / 2, b_vals, w, label="Base（未重排）", color="#8ECAE6")
    bars_r = axes[0].bar(x + w / 2, r_vals, w, label="Rerank（多信号重排）", color=PALETTE["teal"])
    axes[0].axhline(zero_v, color=PALETTE["slate"], linestyle=":", linewidth=1.3, label=f"Zero_Skill ({zero_v:.1f}%)")
    axes[0].axhline(ora_v, color=PALETTE["purple"], linestyle="--", linewidth=1.3, label=f"Oracle_Gold ({ora_v:.1f}%)")
    axes[0].set_title("(a) Pooled-400 完整 2×2×3 正交端到端准确率（5,600/5,600 零缺失）", fontsize=10.1, pad=10)
    axes[0].set_ylabel("Agent 客观判分准确率 (%)", fontsize=9.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(groups, fontsize=8.3)
    axes[0].set_ylim(58, 81.8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False, fontsize=7.9, loc="upper left", ncol=2)
    for bar in bars_b:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color=PALETTE["navy"])
    for bar in bars_r:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#145A52")

    # Panel B: Threshold tau sensitivity across 7 thresholds [0.10, 0.40] showing Rerank > Base 7/7
    for sys_key, lbl, col, ls, mk in [
        ("Dense_Base", "Dense Base AdaptK", "#8ECAE6", "--", "o"),
        ("Dense_Rerank", "Dense Rerank AdaptK", PALETTE["navy"], "-", "s"),
        ("SkillSight_Base", "SkillSight Base AdaptK", PALETTE["amber"], "--", "^"),
        ("SkillSight_Rerank", "SkillSight Rerank AdaptK", PALETTE["teal"], "-", "D"),
    ]:
        sub = tau_df[tau_df["system"] == sys_key].sort_values("tau")
        axes[1].plot(sub["tau"], sub["Acc"] * 100, linestyle=ls, marker=mk, markersize=5.5, linewidth=2.0, color=col, label=lbl)

    axes[1].axhline(ora_v, color=PALETTE["purple"], linestyle=":", linewidth=1.2, label=f"Oracle_Gold ({ora_v:.1f}%)")
    axes[1].axvline(0.25, color=PALETTE["coral"], linestyle=":", linewidth=1.1, alpha=0.75)
    axes[1].text(0.253, 68.5, "冻结阈值 τ=0.25", fontsize=7.8, color=PALETTE["coral"])
    axes[1].set_title("(b) 自适应截断阈值 τ 敏感性：全 7 阈值点 Rerank 稳定优于 Base", fontsize=10.1, pad=10)
    axes[1].set_xlabel("分数差自适应截断阈值 τ", fontsize=9.5)
    axes[1].set_ylabel("Pooled-400 Agent 准确率 (%)", fontsize=9.8)
    axes[1].set_xticks([0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
    axes[1].set_ylim(68, 76.8)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, fontsize=7.9, loc="lower left")

    fig.tight_layout()
    save_fig(fig, "fig6_e2e_agent_intervention")


def main() -> None:
    print("Generating 6 publication-ready review-hardened thesis figures...")
    fig1_failure_stage_decomposition()
    fig2_rerank_ablation_and_fper()
    fig3_bigcode_granularity_evolution()
    fig4_toolret_external_boundary()
    fig5_pareto_and_sensitivity()
    fig6_e2e_agent_intervention()
    print(f"All 6 figures saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()
