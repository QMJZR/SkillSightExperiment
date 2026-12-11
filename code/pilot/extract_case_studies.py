#!/usr/bin/env python
"""Extract 4 representative real case studies from verified prediction logs:
  Case 1: BigCodeBench rescued to Rank-1 by inference-time LLM function-level API coverage (Route A)
  Case 2: ToolQA rescued to Rank-1 by structured functional slot matching (Route B, input_source/action)
  Case 3: MedCalcBench failure boundary where lightweight LLM slot scoring confused clinical formulas
  Case 4: Cross-family FVA trade-off under strict family prior (Q034B / Q041E)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from rerank import load_corpus, load_instances, load_pred_api_map, minmax_per_row

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL = BASE / "标注"
SR = Path(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight\复现实验\SkillSight复现\third_party\SR-Agents-main"
)


def main() -> None:
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2skill = {str(s["skill_id"]): s for s in corpus}
    gold, qtext = load_instances(SR)
    pred_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    pred_apis = load_pred_api_map(AUD / "bc_predicted_apis_glm53flash.jsonl")

    d = np.load(LBL / "dense_top100_8k.npz", allow_pickle=True)
    qids = [str(q) for q in d["query_ids"]]
    tasks = np.array([str(t) for t in d["tasks"]])
    idx = d["indices"].astype(np.int32)
    raw = d["scores"].astype(np.float32)
    s_base = minmax_per_row(raw)
    fam = (pred_fam[idx] == tasks[:, None]).astype(np.float32)
    s_fam = s_base + 1.0 * fam

    ident_re = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
    skill_toks = [
        set(ident_re.findall("\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower()))
        for s in corpus
    ]

    # Case 1: BigCodeBench query where family_oof rank-1 is non-gold, but +0.5*pred_api promotes gold to rank-1
    case1 = None
    for r in np.where(tasks == "bigcodebench")[0]:
        qid = qids[r]
        apis = pred_apis.get(qid, set())
        gs = gold.get(qid, set())
        if not apis or not gs:
            continue
        ord_f = np.argsort(-s_fam[r])
        top1_f = skill_ids[int(idx[r, ord_f[0]])]
        if top1_f in gs:
            continue
        covs = np.array([len(apis & skill_toks[int(idx[r, c])]) / len(apis) for c in range(idx.shape[1])], dtype=np.float32)
        ord_a = np.argsort(-(s_fam[r] + 0.5 * covs))
        top1_a = skill_ids[int(idx[r, ord_a[0]])]
        if top1_a in gs:
            # Prefer a clear contrast where gold cov >> old top1 cov
            c_old = float(covs[ord_f[0]])
            c_new = float(covs[ord_a[0]])
            if c_new - c_old >= 0.4:
                case1 = {
                    "qid": qid,
                    "query": qtext[qid][:260].replace("\n", " "),
                    "pred_apis": sorted(apis),
                    "old_sid": top1_f,
                    "old_name": sid2skill[top1_f].get("name", ""),
                    "old_cov": c_old,
                    "new_sid": top1_a,
                    "new_name": sid2skill[top1_a].get("name", ""),
                    "new_cov": c_new,
                }
                break

    # Case 2 (ToolQA rescued) & Case 3 (MedCalcBench slot confusion) from val_slot_pairs_eval.csv
    pdf = pd.read_csv(AUD / "val_slot_pairs_eval.csv")
    case2, case3 = None, None

    # Find ToolQA where gold has higher slot_w than fm
    for qid, g in pdf[pdf["task"] == "toolqa"].groupby("query_id"):
        gs = g[g["label"] == "gold"]
        fms = g[g["label"] == "fm"]
        if not gs.empty and not fms.empty:
            bg = gs.sort_values("slot_w", ascending=False).iloc[0]
            bf = fms.sort_values("slot_w", ascending=True).iloc[0]
            if bg["slot_w"] - bf["slot_w"] >= 0.35:
                case2 = {
                    "qid": qid,
                    "query": qtext.get(qid, "")[:260].replace("\n", " "),
                    "fm_sid": bf["skill_id"],
                    "fm_name": sid2skill[bf["skill_id"]].get("name", ""),
                    "fm_scores": f"action={bf['action']:.1f}, input={bf['input_source']:.1f}, out={bf['output_contract']:.1f} (slot={bf['slot_w']:.2f})",
                    "gold_sid": bg["skill_id"],
                    "gold_name": sid2skill[bg["skill_id"]].get("name", ""),
                    "gold_scores": f"action={bg['action']:.1f}, input={bg['input_source']:.1f}, out={bg['output_contract']:.1f} (slot={bg['slot_w']:.2f})",
                }
                break

    # Find MedCalcBench where FM scored HIGHER than gold
    for qid, g in pdf[pdf["task"] == "medcalcbench"].groupby("query_id"):
        gs = g[g["label"] == "gold"]
        fms = g[g["label"] == "fm"]
        if not gs.empty and not fms.empty:
            bg = gs.sort_values("slot_w", ascending=True).iloc[0]
            bf = fms.sort_values("slot_w", ascending=False).iloc[0]
            if bf["slot_w"] > bg["slot_w"]:
                case3 = {
                    "qid": qid,
                    "query": qtext.get(qid, "")[:260].replace("\n", " "),
                    "fm_sid": bf["skill_id"],
                    "fm_name": sid2skill[bf["skill_id"]].get("name", ""),
                    "fm_scores": f"action={bf['action']:.1f}, input={bf['input_source']:.1f}, out={bf['output_contract']:.1f} (slot={bf['slot_w']:.2f})",
                    "gold_sid": bg["skill_id"],
                    "gold_name": sid2skill[bg["skill_id"]].get("name", ""),
                    "gold_scores": f"action={bg['action']:.1f}, input={bg['input_source']:.1f}, out={bg['output_contract']:.1f} (slot={bg['slot_w']:.2f})",
                }
                break

    # Case 4: Cross-family FVA trade-off
    fva_df = pd.read_csv(AUD / "fva_impact_family_prior.csv")
    hurt = fva_df[fva_df["adj_rank"] > 10].iloc[0]
    case4 = {
        "pair_id": hurt["pair_id"],
        "qid": hurt["query_id"],
        "task": hurt["task"],
        "sid": hurt["skill_id"],
        "name": sid2skill[str(hurt["skill_id"])].get("name", ""),
        "skill_family": hurt["family"],
        "base_rank": int(hurt["base_rank"]),
        "adj_rank": int(hurt["adj_rank"]),
    }

    md = ["# 代表性 Case Study 案例表（正例挽救与失败边界）", ""]
    if case1:
        md += [
            "## Case 1：BigCodeBench 函数级 API 覆盖度挽救（路线 A 正例）",
            f"- **Query (`{case1['qid']}`)**: {case1['query']}...",
            f"- **推理期预测 API (`glm-5.3-flash`)**: `{', '.join(case1['pred_apis'])}`",
            f"- **仅族先验 Rank-1（错误）**: `{case1['old_sid']}`（{case1['old_name']}），API 覆盖度 = **`{case1['old_cov']:.2f}`**",
            f"- **+函数级 API 后 Rank-1（Gold 挽救）**: `{case1['new_sid']}`（{case1['new_name']}），API 覆盖度 = **`{case1['new_cov']:.2f}`**",
            "",
        ]
    if case2:
        md += [
            "## Case 2：ToolQA 数据源错配由结构化功能槽挽救（路线 B 正例）",
            f"- **Query (`{case2['qid']}`)**: {case2['query']}...",
            f"- **FM 技能**: `{case2['fm_sid']}`（{case2['fm_name']}），槽打分：`{case2['fm_scores']}`",
            f"- **Gold 技能**: `{case2['gold_sid']}`（{case2['gold_name']}），槽打分：`{case2['gold_scores']}`",
            "",
        ]
    if case3:
        md += [
            "## Case 3：MedCalcBench 医学公式变体翻车（轻量级 LLM 槽打分边界）",
            f"- **Query (`{case3['qid']}`)**: {case3['query']}...",
            f"- **误判高分的 FM 技能**: `{case3['fm_sid']}`（{case3['fm_name']}），槽打分：`{case3['fm_scores']}`",
            f"- **被低估的 Gold 技能**: `{case3['gold_sid']}`（{case3['gold_name']}），槽打分：`{case3['gold_scores']}`",
            "",
        ]
    md += [
        "## Case 4：严格族先验对跨族有效替代（FVA）的误伤权衡",
        f"- **Pair (`{case4['pair_id']}` / `{case4['qid']}`，任务 `{case4['task']}`)**: 有效替代技能 `{case4['sid']}`（{case4['name']}，归属族 `{case4['skill_family']}`）",
        f"- **排名变化**: 基线 Rank **`{case4['base_rank']}`** → 严格族先验后跌至 Rank **`{case4['adj_rank']}`**（改用 `nonweb_oof` 仅惩罚 web 类可完全避免该误伤）",
    ]

    out_md = AUD / "case_studies.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    print(f"\nSaved: {out_md}")


if __name__ == "__main__":
    main()
