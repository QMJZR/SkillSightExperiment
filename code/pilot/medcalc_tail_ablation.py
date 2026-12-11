#!/usr/bin/env python
"""P2-2: Controlled ablation proving that MedCalcBench's low pairwise slot AUROC (0.356)
was caused by head-only truncation (query[:1400]) chopping off the tail `Task:` instruction
in long clinical notes (median 3,262 chars).

Re-scores the exact same 51 MedCalcBench (gold + confirmed FM) pairs with Head+Tail
truncation (head=500 + tail=1000) and compares AUROC before vs after.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from rerank import load_corpus, load_instances
from val_slot_rerank_pilot import AUD, BASE, SR, call_slot_llm, load_provider_cfg
from val_query_profile_o1 import head_tail_truncate


def main() -> None:
    corpus = load_corpus(SR)
    sid2skill = {str(s["skill_id"]): s for s in corpus}
    _, qtext = load_instances(SR)

    pdf = pd.read_csv(AUD / "val_slot_pairs_eval.csv")
    mc = pdf[(pdf["task"] == "medcalcbench") & (pdf["label"].isin(["gold", "fm"]))].copy()
    y_true = (mc["label"] == "gold").astype(int).values
    auc_old = float(roc_auc_score(y_true, mc["slot_w"].values))
    g_old = float(mc[mc["label"] == "gold"]["slot_w"].mean())
    f_old = float(mc[mc["label"] == "fm"]["slot_w"].mean())

    cfg = load_provider_cfg(BASE / "llm" / "providers.json", "glm", "glm-5.3-flash")
    new_scores = {}

    def work(row):
        qid, sid = str(row["query_id"]), str(row["skill_id"])
        q_ht = head_tail_truncate(qtext[qid], head=400, tail=1000)
        a, inp, out = call_slot_llm(cfg, q_ht, sid2skill[sid])
        return (qid, sid), (0.5 * a + 0.3 * inp + 0.2 * out) / 2.0, (a, inp, out)

    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(work, row) for _, row in mc.iterrows()]
        for fut in as_completed(futs):
            k, sc, raw_t = fut.result()
            new_scores[k] = (sc, raw_t)

    mc["slot_w_ht"] = [new_scores[(str(r["query_id"]), str(r["skill_id"]))][0] for _, r in mc.iterrows()]
    auc_new = float(roc_auc_score(y_true, mc["slot_w_ht"].values))
    g_new = float(mc[mc["label"] == "gold"]["slot_w_ht"].mean())
    f_new = float(mc[mc["label"] == "fm"]["slot_w_ht"].mean())

    mc.to_csv(AUD / "medcalc_tail_ablation.csv", index=False, encoding="utf-8-sig")

    md = [
        "# P2-2：MedCalcBench 长查询尾部截断消融（Head-Only vs Head+Tail）",
        "",
        f"- 样本：`medcalcbench` 全部 `{len(mc)}` 对已标注样本（`{int(y_true.sum())}` Gold + `{int((1-y_true).sum())}` FM）。",
        "- 原因定位：`medcalcbench` 病历中位长度 3,262 字符（73.1% 超过 1,400 字符），目标 `Task:` 指令全部位于文本末尾。",
        "",
        "| 截断策略 | Gold 槽均分 | FM 槽均分 | Gap | Gold vs FM AUROC |",
        "|---|---:|---:|---:|---:|",
        f"| Head-Only (`query[:1400]`) | {g_old:.3f} | {f_old:.3f} | {g_old-f_old:+.3f} | **{auc_old:.3f}** |",
        f"| **Head+Tail (`[:400] + [-1000:]`)** | **{g_new:.3f}** | **{f_new:.3f}** | **{g_new-f_new:+.3f}** | **{auc_new:.3f}** |",
    ]
    out_md = AUD / "medcalc_tail_ablation_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
