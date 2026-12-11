#!/usr/bin/env python
"""P5-1b Step 1: Prepare ToolRet 1,252 Top-20 (Regime A Clean & Regime B 90.8% Polluted)
pairs package for zero-shot cross-benchmark transfer evaluation of our SRA-Bench
zero-gold distilled `BAAI/bge-reranker-base` on V100.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
EXT = BASE / "outputs" / "external_toolret"
sys.path.insert(0, str(EXT))

from external_toolret_eval import load_queries, minmax_per_row


def head_tail_ce(text: str, head: int = 240, tail: int = 760) -> str:
    if len(text) <= head + tail + 30:
        return text
    return text[:head] + " ... " + text[-tail:]


def main() -> None:
    qids, tasks, qtexts, _ = load_queries()
    tc = pd.read_parquet(EXT / "tools_code.parquet")
    tw = pd.read_parquet(EXT / "tools_web.parquet")
    code_ids = tc["id"].astype(str).tolist()
    code_docs = tc["documentation"].astype(str).tolist()
    web_ids = tw["id"].astype(str).tolist()
    web_docs = tw["documentation"].astype(str).tolist()
    all_ids = code_ids + web_ids
    all_docs = code_docs + web_docs

    regimes = [
        ("RegimeA_CleanCode", EXT / "toolret_qwen3_regimeA_top100.npz", EXT / "_oof_fam_RegimeA_CleanCode.npy", code_ids),
        ("RegimeB_WebPolluted", EXT / "toolret_qwen3_regimeB_top100.npz", EXT / "_oof_fam_RegimeB_WebPolluted.npy", all_ids),
    ]

    uniq_pairs = set()
    ref_tids = set()
    id2doc = dict(zip(all_ids, all_docs))

    for rname, npz_p, oof_p, tids in regimes:
        d = np.load(npz_p, allow_pickle=True)
        idx = d["indices"].astype(np.int32)
        norm = minmax_per_row(d["scores"].astype(np.float32))
        pred_fam = np.load(oof_p, allow_pickle=True).astype(str)
        fam_oof = (pred_fam[idx] == tasks[:, None]).astype(np.float32)
        s_fam = norm + 1.0 * fam_oof
        ord_f = np.argsort(-s_fam, axis=1)[:, :20]
        for r, qid in enumerate(qids):
            for pos in range(20):
                ti = int(idx[r, int(ord_f[r, pos])])
                tid = tids[ti]
                uniq_pairs.add((qid, tid))
                ref_tids.add(tid)

    pairs = [{"qid": q, "tid": t} for q, t in sorted(uniq_pairs)]
    q_texts = {q: head_tail_ce(qt) for q, qt in zip(qids, qtexts)}
    t_texts = {t: id2doc[t][:1200] for t in sorted(ref_tids)}

    out_p = EXT / "toolret_ce_eval_pairs.json.gz"
    with gzip.open(out_p, "wt", encoding="utf-8") as fh:
        json.dump({"pairs": pairs, "q_texts": q_texts, "t_texts": t_texts}, fh, ensure_ascii=False)
    print(f"Saved: {out_p} ({out_p.stat().st_size/1024/1024:.2f} MB), pairs={len(pairs)}, uniq_tools={len(ref_tids)}")


if __name__ == "__main__":
    main()
