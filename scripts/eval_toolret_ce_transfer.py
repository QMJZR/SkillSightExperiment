#!/usr/bin/env python
"""P5-1b Step 3: Evaluate ZERO-SHOT CROSS-BENCHMARK TRANSFER of our SRA-Bench
zero-gold distilled `BAAI/bge-reranker-base` onto ToolRet 1,252 queries
(Regime A Clean 3,794 vs Regime B 90.8% Web-Polluted 41,086) with 10,000-iter bootstrap.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
EXT = BASE / "outputs" / "external_toolret"
sys.path.insert(0, str(EXT))

from external_toolret_dense import paired_bootstrap_p, per_query_r1_r5_r10_mrr
from external_toolret_eval import QUERY_FILES, eval_metrics, load_queries, minmax_per_row


def main() -> None:
    qids, tasks, _, gold = load_queries()
    tc = pd.read_parquet(EXT / "tools_code.parquet")
    tw = pd.read_parquet(EXT / "tools_web.parquet")
    code_ids = tc["id"].astype(str).tolist()
    code_fams = np.array([sid.rsplit("_tool_", 1)[0] for sid in code_ids])
    web_ids = tw["id"].astype(str).tolist()
    web_fams = np.array(["web"] * len(web_ids))

    sc = np.load(EXT / "toolret_ce_transfer_scores.npz", allow_pickle=True)
    zs_map: Dict[Tuple[str, str], float] = {
        (str(q), str(t)): float(z) for q, t, z in zip(sc["qids"], sc["tids"], sc["zs_scores"])
    }
    dist_map: Dict[Tuple[str, str], float] = {
        (str(q), str(t)): float(d) for q, t, d in zip(sc["qids"], sc["tids"], sc["dist_scores"])
    }
    zs_ms = float(sc["zs_ms_per_q"][0])
    dist_ms = float(sc["dist_ms_per_q"][0])

    regimes = [
        ("RegimeA_CleanCode", EXT / "toolret_qwen3_regimeA_top100.npz", EXT / "_oof_fam_RegimeA_CleanCode.npy", code_ids, code_fams),
        ("RegimeB_WebPolluted", EXT / "toolret_qwen3_regimeB_top100.npz", EXT / "_oof_fam_RegimeB_WebPolluted.npy", code_ids + web_ids, np.concatenate([code_fams, web_fams])),
    ]
    all_rows = np.arange(len(qids), dtype=np.int32)
    rows = []
    task_rows = []

    for rname, npz_p, oof_p, tids, tfams in regimes:
        d = np.load(npz_p, allow_pickle=True)
        idx = d["indices"].astype(np.int32)
        raw = d["scores"].astype(np.float32)
        norm = minmax_per_row(raw)
        pred_fam = np.load(oof_p, allow_pickle=True).astype(str)
        fam_oof = (pred_fam[idx] == tasks[:, None]).astype(np.float32)
        s_fam = norm + 1.0 * fam_oof

        ord_f = np.argsort(-s_fam, axis=1)
        top20 = np.zeros_like(norm, dtype=bool)
        zs_m = np.zeros_like(norm, dtype=np.float32)
        dist_m = np.zeros_like(norm, dtype=np.float32)
        for r, qid in enumerate(qids):
            for pos in range(20):
                c = int(ord_f[r, pos])
                top20[r, c] = True
                tid = tids[int(idx[r, c])]
                zs_m[r, c] = zs_map.get((qid, tid), 0.0)
                dist_m[r, c] = dist_map.get((qid, tid), 0.0)

        def norm20(m):
            out = np.zeros_like(m, dtype=np.float32)
            for r in range(m.shape[0]):
                mk = top20[r]
                v = m[r, mk]
                lo, hi = float(v.min()), float(v.max())
                out[r, mk] = (v - lo) / (hi - lo) if hi - lo > 1e-8 else 0.5
            return out

        zs_n = norm20(zs_m)
        dist_n = norm20(dist_m)
        t20_b = np.where(top20, 5.0, 0.0).astype(np.float32)

        r1_f, r5_f, r10_f, mrr_f = per_query_r1_r5_r10_mrr(s_fam, idx, tids, qids, gold, all_rows)
        configs = [
            ("1_family_oof", s_fam),
            ("2_fam+bge_zeroshot(w=0.5)", s_fam + t20_b + 0.5 * zs_n),
            ("3_fam+sra_distilled_transfer(w=0.5)", s_fam + t20_b + 0.5 * dist_n),
            ("4_fam+sra_distilled_transfer(w=0.8)", s_fam + t20_b + 0.8 * dist_n),
        ]
        for cname, smat in configs:
            m = eval_metrics(np.argsort(-smat, axis=1), all_rows, idx, tids, qids, gold, tfams, tasks)
            row = {"regime": rname, "config": cname, **m}
            if not cname.startswith("1_"):
                r1_a, r5_a, r10_a, mrr_a = per_query_r1_r5_r10_mrr(smat, idx, tids, qids, gold, all_rows)
                _, sg1 = paired_bootstrap_p(r1_a, r1_f)
                _, sg5 = paired_bootstrap_p(r5_a, r5_f)
                _, sg10 = paired_bootstrap_p(r10_a, r10_f)
                _, sgm = paired_bootstrap_p(mrr_a, mrr_f)
                row.update({
                    "dR1": float(np.mean(r1_a - r1_f)), "sig1": sg1,
                    "dR5": float(np.mean(r5_a - r5_f)), "sig5": sg5,
                    "dR10": float(np.mean(r10_a - r10_f)), "sig10": sg10,
                    "dMRR": float(np.mean(mrr_a - mrr_f)), "sigM": sgm,
                })
            rows.append(row)

        r1_d, r5_d, r10_d, mrr_d = per_query_r1_r5_r10_mrr(s_fam + t20_b + 0.5 * dist_n, idx, tids, qids, gold, all_rows)
        for fam in sorted(QUERY_FILES):
            mk = tasks == fam
            task_rows.append({
                "regime": rname, "task": fam, "n": int(mk.sum()),
                "fam_R1": float(r1_f[mk].mean()), "tr_R1": float(r1_d[mk].mean()), "dR1": float((r1_d[mk] - r1_f[mk]).mean()),
                "fam_R5": float(r5_f[mk].mean()), "tr_R5": float(r5_d[mk].mean()), "dR5": float((r5_d[mk] - r5_f[mk]).mean()),
                "fam_R10": float(r10_f[mk].mean()), "tr_R10": float(r10_d[mk].mean()), "dR10": float((r10_d[mk] - r10_f[mk]).mean()),
            })

    df = pd.DataFrame(rows)
    dft = pd.DataFrame(task_rows)
    df.to_csv(EXT / "external_toolret_ce_transfer.csv", index=False, encoding="utf-8-sig")
    dft.to_csv(EXT / "external_toolret_ce_transfer_per_task.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P5-1b：SRA-Bench 零 Gold 蒸馏 Cross-Encoder 跨基准零样本迁移至 ToolRet（全量 1,252 条）",
        "",
        f"- **零样本迁移设置**：模型仅在 SRA-Bench 1,123 条无标注查询上蒸馏（**0 条 ToolRet 训练样本，0 次 LLM 调用**），推理延迟 `{dist_ms:.2f} ms/query`（vs Zero-Shot `{zs_ms:.2f} ms/query`）。",
        "",
        "## 1. 全量 1,252 条总表（Qwen3-Embedding-0.6B Top-20）",
        "",
        "| 候选池环境 | 配置 | R@1 (Δ vs fam) | R@5 (Δ vs fam) | R@10 (Δ vs fam) | MRR@10 (Δ vs fam) | fail@10 |",
        "|---|---|---|---|---|---|---:|",
    ]
    for _, r in df.iterrows():
        if r["config"].startswith("1_"):
            md.append(f"| `{r['regime']}` | `{r['config']}` | {r['R@1']:.4f} | {r['R@5']:.4f} | {r['R@10']:.4f} | {r['MRR@10']:.4f} | {r['fail@10']:.1%} |")
        else:
            md.append(
                f"| `{r['regime']}` | **`{r['config']}`** | "
                f"**{r['R@1']:.4f}** ({r['dR1']:+.4f} {r['sig1']}) | "
                f"**{r['R@5']:.4f}** ({r['dR5']:+.4f} {r['sig5']}) | "
                f"**{r['R@10']:.4f}** ({r['dR10']:+.4f} {r['sig10']}) | "
                f"**{r['MRR@10']:.4f}** ({r['dMRR']:+.4f} {r['sigM']}) | {r['fail@10']:.1%} |"
            )

    md += [
        "",
        "## 2. 分任务拆解（SRA-Distilled Transfer `w=0.5`，Regime A 干净池）",
        "",
        "| 子任务 | n | R@1 (fam→Transfer) | ΔR@1 | R@5 (fam→Transfer) | ΔR@5 | R@10 (fam→Transfer) | ΔR@10 |",
        "|---|---:|---|---:|---|---:|---|---:|",
    ]
    for _, r in dft[dft["regime"] == "RegimeA_CleanCode"].iterrows():
        md.append(
            f"| `{r['task']}` | {int(r['n'])} | {r['fam_R1']:.4f}→**{r['tr_R1']:.4f}** | {r['dR1']:+.4f} | "
            f"{r['fam_R5']:.4f}→**{r['tr_R5']:.4f}** | {r['dR5']:+.4f} | {r['fam_R10']:.4f}→**{r['tr_R10']:.4f}** | {r['dR10']:+.4f} |"
        )

    out_md = EXT / "external_toolret_ce_transfer_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
