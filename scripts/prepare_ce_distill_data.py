#!/usr/bin/env python
"""P4-1 Step 1: Prepare strictly leak-free, zero-gold-label distillation dataset
for fine-tuning a lightweight Function-Aware Cross-Encoder (`BAAI/bge-reranker-base`) on V100.

Split design (ZERO query overlap, ZERO gold labels used in training):
  - `eval_holdout600`: Exact same 600 stratified unseen queries from P2-3 (100/task,
    loaded from `holdout600_query_profiles_glm53flash.jsonl` minus Val-200).
  - `train_distill`: Val-200 + 1,000 additional queries (strictly disjoint from
    `eval_holdout600`), ~200 queries per task = 1,200 queries total.
  - `eval_unseen_all`: All remaining 4,200 queries (including `eval_holdout600`)
    strictly unseen during distillation.

Teacher signal (ZERO gold labels):
  - For each query, take Top-20 candidates after `family_oof` (union of Dense & SkillSight
    Top-15/20) and compute continuous soft target in [0, 1] from:
      * `func_v3` offline functional match (O(1) query profile + BigCode pred_api + exec + constr)
      * blended with `val_slot` LLM pairwise score where available (for Val-200 non-medcalc).
  - Inputs use Head+Tail truncation (`head=220, tail=680` chars) so long clinical notes
    (`medcalcbench`) always preserve their tail `Task:` instruction!

Outputs a compact `.jsonl.gz` package ready to upload to V100 GPU 0/1.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from rerank import (
    TASKS,
    compute_constraint_matrix,
    compute_executability_scores,
    compute_pred_api_cov_matrix,
    load_corpus,
    load_instances,
    load_pred_api_map,
    minmax_per_row,
)
from val_query_profile_o1 import AUD, LBL, SR, TOKEN_RE, score_profile_match


def head_tail_ce(text: str, head: int = 240, tail: int = 760) -> str:
    if len(text) <= head + tail + 30:
        return text
    return text[:head] + " ... " + text[-tail:]


def skill_text_ce(s: dict) -> str:
    name = str(s.get("name", "")).strip()
    desc = str(s.get("description", "")).strip()
    content = str(s.get("content", "")).strip()
    return f"{name} | {desc}\n{content[:1000]}"


def main() -> None:
    print("[1/4] Loading corpus, instances, OOF families, and zero-gold teacher caches...")
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    _, qtext = load_instances(SR)
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    exec_scores = compute_executability_scores(corpus)
    pred_api_map = load_pred_api_map(AUD / "bc_predicted_apis_glm53flash.jsonl")

    prof_map: Dict[str, dict] = {}
    for ln in (AUD / "sra5400_query_profiles_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok") and isinstance(o.get("profile"), dict):
                prof_map[str(o["query_id"])] = o["profile"]

    slot_map: Dict[tuple, float] = {}
    slot_path = AUD / "val_slot_scores_glm53flash.jsonl"
    if slot_path.exists():
        for ln in slot_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok"):
                    sc = (0.5 * float(o["action"]) + 0.3 * float(o["input_source"]) + 0.2 * float(o["output_contract"])) / 2.0
                    slot_map[(str(o["query_id"]), str(o["skill_id"]))] = sc

    # Exact Val-200 and Holdout-600 sets
    ps = pd.read_csv(LBL / "pilot_sample.csv")
    ps["query_id"] = ps["query_id"].astype(str)
    val_set = set(ps[ps["split"] == "validation"]["query_id"])

    h600_set = set()
    for ln in (AUD / "holdout600_query_profiles_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok"):
                h600_set.add(str(o["query_id"]))
    h600_set -= val_set

    # Load Dense and SkillSight Top-100
    d_den = np.load(LBL / "dense_top100_8k.npz", allow_pickle=True)
    d_ss = np.load(AUD / "skillsight_top100.npz", allow_pickle=True)
    qids = [str(q) for q in d_den["query_ids"]]
    tasks = np.array([str(t) for t in d_den["tasks"]])
    assert qids == [str(q) for q in d_ss["query_ids"]]

    # Build train_set: Val-200 + 1,000 stratified other queries (disjoint from h600_set)
    rng = np.random.default_rng(2026)
    train_set = set(val_set)
    for t in TASKS:
        cur_t = sum(1 for q, tk in zip(qids, tasks) if tk == t and q in train_set)
        need = max(0, 200 - cur_t)
        pool = [q for q, tk in zip(qids, tasks) if tk == t and q not in train_set and q not in h600_set]
        if need > 0 and pool:
            chosen = rng.choice(pool, size=min(need, len(pool)), replace=False).tolist()
            train_set.update(chosen)

    eval_unseen = set(qids) - train_set
    assert len(train_set & h600_set) == 0
    assert h600_set.issubset(eval_unseen)
    print(f"      Splits: train_distill={len(train_set)}, eval_holdout600={len(h600_set)}, eval_unseen_all={len(eval_unseen)}")

    print("[2/4] Precomputing skill text views & zero-gold teacher scores...")
    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]
    skill_ce_txt = [skill_text_ce(s) for s in corpus]

    def compute_top_k_teacher(d_npz, ret_name: str, top_k: int = 20):
        idx = d_npz["indices"].astype(np.int32)
        raw = d_npz["scores"].astype(np.float32)
        s_base = minmax_per_row(raw)
        fam_oof = (oof_fam[idx] == tasks[:, None]).astype(np.float32)
        s_fam = s_base + (1.0 if ret_name == "Dense" else 2.0) * fam_oof

        bc_mask = (tasks == "bigcodebench")[:, None]
        exec_ind = np.where(bc_mask, (exec_scores[idx] > 0).astype(np.float32), 0.0).astype(np.float32)
        constr_mat, _ = compute_constraint_matrix(corpus, qids, qtext, idx)
        pred_api_mat = compute_pred_api_cov_matrix(corpus, qids, idx, pred_api_map)

        pmat = np.zeros_like(s_base, dtype=np.float32)
        for r, qid in enumerate(qids):
            prof = prof_map.get(qid)
            if not prof:
                continue
            for c in range(idx.shape[1]):
                si = int(idx[r, c])
                pmat[r, c] = score_profile_match(prof, skill_heads[si], skill_fulls[si], skill_toks[si])
        pmat_norm = minmax_per_row(pmat)

        # Zero-gold teacher score in [0, 1]
        teacher = pmat_norm.copy()
        # Add BigCode predicted API signal (also zero-gold)
        bc_rows = np.where(tasks == "bigcodebench")[0]
        if len(bc_rows) > 0:
            api_norm = minmax_per_row(pred_api_mat[bc_rows])
            teacher[bc_rows] = 0.55 * pmat_norm[bc_rows] + 0.35 * api_norm + 0.10 * exec_ind[bc_rows]
        # Add explicit constraint signal where active
        has_c = constr_mat.max(axis=1) > 0
        teacher[has_c] = 0.8 * teacher[has_c] + 0.2 * constr_mat[has_c]

        ord_fam = np.argsort(-s_fam, axis=1)[:, :top_k]
        return idx, ord_fam, teacher

    idx_den, ord_den, tea_den = compute_top_k_teacher(d_den, "Dense", top_k=20)
    idx_ss, ord_ss, tea_ss = compute_top_k_teacher(d_ss, "SkillSight", top_k=20)

    print("[3/4] Exporting train_distill pairs (Dense+SkillSight union Top-20) & eval Top-20 pairs...")
    out_dir = AUD / "ce_distill_pkg"
    out_dir.mkdir(exist_ok=True)

    # Save unique skill texts referenced
    ref_sids = set()
    train_pairs: List[dict] = []
    for r, qid in enumerate(qids):
        if qid not in train_set:
            continue
        tk = str(tasks[r])
        q_ce = head_tail_ce(qtext[qid])
        seen_si = {}
        for idx_m, ord_m, tea_m in [(idx_den, ord_den, tea_den), (idx_ss, ord_ss, tea_ss)]:
            for pos in range(20):
                c = int(ord_m[r, pos])
                si = int(idx_m[r, c])
                y = float(tea_m[r, c])
                # Blend Val-200 LLM pairwise slot score (except medcalcbench which had [:1400] truncation)
                if tk != "medcalcbench" and (qid, skill_ids[si]) in slot_map:
                    y = 0.5 * y + 0.5 * slot_map[(qid, skill_ids[si])]
                if si not in seen_si or y > seen_si[si]:
                    seen_si[si] = y
        for si, y in seen_si.items():
            ref_sids.add(si)
            train_pairs.append({"qid": qid, "task": tk, "si": si, "y": round(float(y), 4)})

    # Export eval pairs for Holdout-600 (Top-20 for Dense and SkillSight) AND Unseen-4,200 (Top-20)
    eval_pairs_h600: List[dict] = []
    eval_pairs_all: List[dict] = []
    for r, qid in enumerate(qids):
        if qid not in eval_unseen:
            continue
        uniq_si = set()
        for idx_m, ord_m in [(idx_den, ord_den), (idx_ss, ord_ss)]:
            for pos in range(20):
                si = int(idx_m[r, int(ord_m[r, pos])])
                uniq_si.add(si)
        for si in sorted(uniq_si):
            ref_sids.add(si)
            rec = {"qid": qid, "si": si}
            eval_pairs_all.append(rec)
            if qid in h600_set:
                eval_pairs_h600.append(rec)

    q_texts_out = {qid: head_tail_ce(qtext[qid]) for qid in qids}
    s_texts_out = {str(si): skill_ce_txt[si] for si in sorted(ref_sids)}

    print(f"      train_pairs={len(train_pairs)}, eval_h600_pairs={len(eval_pairs_h600)}, eval_unseen4200_pairs={len(eval_pairs_all)}, uniq_skills={len(ref_sids)}")

    print("[4/4] Writing gzipped package for V100 upload...")
    with gzip.open(out_dir / "ce_distill_data.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "train_qids": sorted(train_set),
                "h600_qids": sorted(h600_set),
                "eval_unseen_qids": sorted(eval_unseen),
                "train_pairs": train_pairs,
                "eval_pairs_h600": eval_pairs_h600,
                "eval_pairs_all": eval_pairs_all,
                "q_texts": q_texts_out,
                "s_texts": s_texts_out,
            },
            fh,
            ensure_ascii=False,
        )
    size_mb = (out_dir / "ce_distill_data.json.gz").stat().st_size / (1024 * 1024)
    print(f"Saved: {out_dir / 'ce_distill_data.json.gz'} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
