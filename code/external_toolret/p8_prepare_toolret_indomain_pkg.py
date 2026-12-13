#!/usr/bin/env python
"""P8-B3 Step 1: Prepare ToolRet unified metadata-free `fam_pred_soft` Top-20 CE pairs
AND strictly zero-Gold in-domain distillation split (`Train-626` -> `Unseen-626`).

1. Collects ALL Top-20 `(qid, tid)` pairs under 100% metadata-free `fam_pred_soft`
   across BOTH Regime A (Clean 3,794) and Regime B (90.8% Web-Polluted 41,086)
   so `bge_zeroshot` and `sra_distilled_transfer` achieve 100.00% real V100 coverage!
2. Constructs a stratified 50/50 split (`Train-626` zero-Gold queries vs `Unseen-626`
   strictly unseen test queries, seed=2026) with zero-Gold multi-signal soft teacher
   targets on `Train-626` for in-domain zero-Gold distillation on V100 GPU 1.
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

EXT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXT))

from external_toolret_eval import QUERY_FILES, load_queries, minmax_per_row

TOKEN_RE = re.compile(r"[a-z0-9_]+")


def head_tail_ce(text: str, head: int = 240, tail: int = 760) -> str:
    if len(text) <= head + tail + 30:
        return text
    return text[:head] + " ... " + text[-tail:]


def score_profile_tool(prof: dict, doc_low: str, doc_toks: set) -> float:
    if not prof:
        return 0.0

    def hit(phrase: str) -> float:
        p = str(phrase).strip().lower()
        if not p:
            return 0.0
        if p in doc_low:
            return 1.0
        pt = TOKEN_RE.findall(p)
        if not pt:
            return 0.0
        return 0.65 * (sum(1 for t in pt if t in doc_toks) / len(pt))

    m_l = prof.get("methods_or_apis", [])
    d_l = prof.get("data_source_or_domain", [])
    k_l = prof.get("key_terms", [])
    sm = float(np.mean([hit(x) for x in m_l])) if m_l else 0.0
    sd = float(np.mean([hit(x) for x in d_l])) if d_l else 0.0
    sk = float(np.mean([hit(x) for x in k_l])) if k_l else 0.0
    return 0.55 * sm + 0.25 * sd + 0.20 * sk


def main() -> None:
    qids, tasks, qtexts, _ = load_queries()  # Note: gold `_` is intentionally ignored (ZERO gold labels!)
    tc = pd.read_parquet(EXT / "tools_code.parquet")
    tw = pd.read_parquet(EXT / "tools_web.parquet")
    code_ids = tc["id"].astype(str).tolist()
    code_docs = tc["documentation"].astype(str).tolist()
    web_ids = tw["id"].astype(str).tolist()
    web_docs = tw["documentation"].astype(str).tolist()
    all_ids = code_ids + web_ids
    all_docs = code_docs + web_docs
    id2doc = dict(zip(all_ids, all_docs))

    oof_q_probs = np.load(EXT / "_oof_pred_query_probs_5fold.npy").astype(np.float32)
    q_classes = np.load(EXT / "_oof_pred_query_classes.npy", allow_pickle=True).astype(str).tolist()
    cls2i = {c: i for i, c in enumerate(q_classes)}

    # Load existing ToolRet CE cache to identify missing pairs under fam_pred_soft
    sc_old = np.load(EXT / "toolret_ce_transfer_scores.npz", allow_pickle=True)
    zs_old = {(str(q), str(t)): float(z) for q, t, z in zip(sc_old["qids"], sc_old["tids"], sc_old["zs_scores"])}
    cached_old = set(zs_old.keys())

    # Load O(1) profiles & optional pairwise slot scores (zero-gold)
    prof_map: Dict[str, dict] = {}
    for ln in (EXT / "toolret1252_query_profiles_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok") and isinstance(o.get("profile"), dict):
                prof_map[str(o.get("qid", o.get("query_id", "")))] = o["profile"]

    slot_map: Dict[Tuple[str, str], float] = {}
    slot_p = EXT / "toolret_slot_scores_glm53flash.jsonl"
    if slot_p.exists():
        for ln in slot_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok"):
                    qid_s = str(o.get("qid", o.get("query_id", "")))
                    tid_s = str(o.get("tid", o.get("tool_id", "")))
                    sc = (0.5 * float(o.get("a", o.get("action", 0))) + 0.3 * float(o.get("i", o.get("input_source", 0))) + 0.2 * float(o.get("o", o.get("output_contract", 0)))) / 2.0
                    slot_map[(qid_s, tid_s)] = sc

    # Stratified 50/50 split: Train-626 vs Unseen-626
    rng = np.random.default_rng(2026)
    train_qids: Set[str] = set()
    for fam in sorted(QUERY_FILES):
        pool = sorted([q for q, t in zip(qids, tasks) if t == fam])
        n_tr = len(pool) // 2
        chosen = rng.choice(pool, size=n_tr, replace=False).tolist()
        train_qids.update(chosen)
    unseen_qids = sorted(set(qids) - train_qids)
    print(f"[ToolRet P8-B3] Split: train={len(train_qids)}, unseen={len(unseen_qids)} (total={len(qids)})", flush=True)

    regimes = [
        ("RegimeA_CleanCode", EXT / "toolret_qwen3_regimeA_top100.npz", EXT / "_oof_fam_RegimeA_CleanCode.npy", code_ids),
        ("RegimeB_WebPolluted", EXT / "toolret_qwen3_regimeB_top100.npz", EXT / "_oof_fam_RegimeB_WebPolluted.npy", all_ids),
    ]

    missing_eval_pairs: Set[Tuple[str, str]] = set()
    all_soft_top20_pairs: Set[Tuple[str, str]] = set()
    ref_tids: Set[str] = set()
    train_pair_targets: Dict[Tuple[str, str], List[float]] = {}

    for rname, npz_p, oof_p, tids in regimes:
        d = np.load(npz_p, allow_pickle=True)
        idx = d["indices"].astype(np.int32)
        norm = minmax_per_row(d["scores"].astype(np.float32))
        pred_fam = np.load(oof_p, allow_pickle=True).astype(str)
        f6 = np.array([cls2i.get(str(f), -1) for f in pred_fam], dtype=np.int32)

        cs6 = f6[idx]
        fam_soft = np.zeros_like(norm, dtype=np.float32)
        vm = cs6 >= 0
        rids = np.broadcast_to(np.arange(len(qids))[:, None], idx.shape)
        fam_soft[vm] = oof_q_probs[rids[vm], cs6[vm]]
        s_fam = norm + 1.0 * fam_soft
        ord_f = np.argsort(-s_fam, axis=1)[:, :20]

        for r, qid in enumerate(qids):
            top_cols = [int(c) for c in ord_f[r]]
            top_tids = [tids[int(idx[r, c])] for c in top_cols]
            for tid in top_tids:
                all_soft_top20_pairs.add((qid, tid))
                ref_tids.add(tid)
                if (qid, tid) not in cached_old:
                    missing_eval_pairs.add((qid, tid))

            if qid in train_qids:
                # Zero-Gold soft target on Top-20 candidates: blend normalized Qwen3 + O(1) profile + lexical overlap (+ slot if cached)
                prof = prof_map.get(qid, {})
                q_toks = set(TOKEN_RE.findall(qtexts[r].lower()))
                p_raw, lex_raw, qw_raw = [], [], []
                for c, tid in zip(top_cols, top_tids):
                    dl = id2doc[tid].lower()
                    dt = set(TOKEN_RE.findall(dl))
                    p_raw.append(score_profile_tool(prof, dl, dt))
                    lex_raw.append(len(q_toks & dt) / max(len(q_toks), 1))
                    qw_raw.append(float(norm[r, c]))

                def mm1d(v: List[float]) -> np.ndarray:
                    a = np.array(v, dtype=np.float32)
                    lo, hi = float(a.min()), float(a.max())
                    return (a - lo) / (hi - lo) if hi - lo > 1e-8 else np.full_like(a, 0.5)

                pn, ln, qn = mm1d(p_raw), mm1d(lex_raw), mm1d(qw_raw)
                for j, tid in enumerate(top_tids):
                    y = float(0.50 * qn[j] + 0.30 * pn[j] + 0.20 * ln[j])
                    if (qid, tid) in slot_map:
                        y = 0.65 * y + 0.35 * slot_map[(qid, tid)]
                    train_pair_targets.setdefault((qid, tid), []).append(float(np.clip(y, 0.0, 1.0)))

    train_pairs = [
        {"qid": q, "tid": t, "y": float(np.mean(ys))}
        for (q, t), ys in sorted(train_pair_targets.items())
    ]
    unseen_set = set(unseen_qids)
    eval_unseen_pairs = [
        {"qid": q, "tid": t}
        for (q, t) in sorted(all_soft_top20_pairs)
        if q in unseen_set
    ]
    missing_list = [{"qid": q, "tid": t} for (q, t) in sorted(missing_eval_pairs)]

    q_texts = {q: head_tail_ce(qt) for q, qt in zip(qids, qtexts)}
    t_texts = {t: id2doc[t][:1200] for t in sorted(ref_tids)}

    out_p = EXT / "p8_toolret_indomain_pkg.json.gz"
    with gzip.open(out_p, "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "train_qids": sorted(train_qids),
                "unseen_qids": unseen_qids,
                "train_pairs": train_pairs,
                "eval_unseen_pairs": eval_unseen_pairs,
                "missing_transfer_pairs": missing_list,
                "q_texts": q_texts,
                "t_texts": t_texts,
            },
            fh,
            ensure_ascii=False,
        )
    print(
        f"[ToolRet P8-B3] Saved {out_p} ({out_p.stat().st_size/1024/1024:.2f} MB) | "
        f"train_pairs={len(train_pairs)}, eval_unseen_pairs={len(eval_unseen_pairs)}, missing_transfer_pairs={len(missing_list)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
