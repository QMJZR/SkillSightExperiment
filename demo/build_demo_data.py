#!/usr/bin/env python
"""Build compact self-contained `demo/demo_data.json` for the Interactive
SkillSight-Rerank Thesis Defense Web Demo.

Includes:
  - 24 real SRA-Bench queries (4 per task across all 6 tasks, prioritizing classic
    FM-interception and thesis Case Study queries from Unseen-4,277 + Val).
  - Full candidate signals (s_base, family_oof, func_v3, bge_distilled) for Top-15
    on both Dense and SkillSight so the UI supports real-time weight sliders!
  - All 636 non-web domain skills + 150 web distractors for live custom-query search.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL = BASE / "标注"
DEMO = BASE / "demo"
DEMO.mkdir(exist_ok=True)
sys.path.insert(0, str(AUD))

from rerank import (
    TASKS,
    compute_constraint_matrix,
    compute_executability_scores,
    compute_pred_api_cov_matrix,
    load_corpus,
    load_instances,
    load_pred_api_map,
    minmax_per_row,
    true_family_of,
)
from val_query_profile_o1 import SR, TOKEN_RE, score_profile_match


def main() -> None:
    print("[1/3] Loading corpus, profiles, and distilled CE scores...", flush=True)
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    gold, qtext = load_instances(SR)
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    exec_scores = compute_executability_scores(corpus)
    pred_api_map = load_pred_api_map(AUD / "bc_predicted_apis_glm53flash.jsonl")

    prof_map: Dict[str, dict] = {}
    for ln in (AUD / "sra5400_query_profiles_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok") and isinstance(o.get("profile"), dict):
                prof_map[str(o["query_id"])] = o["profile"]

    sc_npz = np.load(AUD / "ce_distill_pkg" / "ce_bge_base_unseen4200_scores.npz", allow_pickle=True)
    dist_map: Dict[Tuple[str, int], float] = {
        (str(q), int(si)): float(d)
        for q, si, d in zip(sc_npz["qids"], sc_npz["sis"], sc_npz["dist_scores"])
    }
    unseen_qids = set(str(q) for q in sc_npz["qids"])

    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]

    print("[2/3] Selecting 24 showcase queries (4 per task) with strong rerank gains...", flush=True)
    d_den = np.load(LBL / "dense_top100_8k.npz", allow_pickle=True)
    d_ss = np.load(AUD / "skillsight_top100.npz", allow_pickle=True)
    qids = [str(q) for q in d_den["query_ids"]]
    tasks = np.array([str(t) for t in d_den["tasks"]])
    qid2r = {q: i for i, q in enumerate(qids)}

    def get_row_signals(d_npz, r: int, ret_name: str):
        idx_r = d_npz["indices"][r].astype(np.int32)
        raw_r = d_npz["scores"][r].astype(np.float32)
        lo, hi = float(raw_r.min()), float(raw_r.max())
        s_base = (raw_r - lo) / (hi - lo) if hi - lo > 1e-8 else np.full_like(raw_r, 0.5)
        tk = str(tasks[r])
        fam = (oof_fam[idx_r] == tk).astype(np.float32)
        qid = qids[r]
        prof = prof_map.get(qid, {})
        p_raw = np.array([score_profile_match(prof, skill_heads[int(si)], skill_fulls[int(si)], skill_toks[int(si)]) for si in idx_r], dtype=np.float32)
        plo, phi = float(p_raw.min()), float(p_raw.max())
        p_norm = (p_raw - plo) / (phi - plo) if phi - plo > 1e-8 else np.zeros_like(p_raw)

        # CE distilled normalized over available Top-20
        ce_raw = np.array([dist_map.get((qid, int(si)), np.nan) for si in idx_r], dtype=np.float32)
        valid_ce = ~np.isnan(ce_raw)
        ce_norm = np.zeros_like(s_base)
        if valid_ce.sum() >= 2:
            v = ce_raw[valid_ce]
            clo, chi = float(v.min()), float(v.max())
            ce_norm[valid_ce] = (v - clo) / (chi - clo) if chi - clo > 1e-8 else 0.5
        return idx_r, s_base, fam, p_norm, ce_norm

    pinned = ["bigcodebench_00051", "toolqa_00166", "medcalcbench_00764"]
    chosen_qids = []
    for tk in TASKS:
        tk_chosen = [q for q in pinned if q in qid2r and tasks[qid2r[q]] == tk]
        # Find unseen queries where func_v3 or CE lifts gold to rank 1
        cands = []
        for r, q in enumerate(qids):
            if tasks[r] != tk or q in tk_chosen or q not in unseen_qids:
                continue
            gs = gold.get(q, set())
            if not gs:
                continue
            idx_r, sb, fm, pn, cn = get_row_signals(d_ss, r, "SkillSight")
            s_fam = sb + 2.0 * fm
            s_hyb = s_fam + 0.5 * pn + 0.5 * cn
            top_base = skill_ids[int(idx_r[int(np.argmax(sb))])]
            top_fam = skill_ids[int(idx_r[int(np.argmax(s_fam))])]
            top_hyb = skill_ids[int(idx_r[int(np.argmax(s_hyb))])]
            gain = (2 if (top_hyb in gs and top_fam not in gs) else 0) + (1 if (top_hyb in gs and top_base not in gs) else 0)
            if gain > 0:
                cands.append((gain, q))
            if len(cands) >= 20:
                break
        cands.sort(key=lambda x: -x[0])
        for _, q in cands:
            if len(tk_chosen) >= 4:
                break
            tk_chosen.append(q)
        chosen_qids.extend(tk_chosen[:4])

    cases = []
    for q in chosen_qids:
        r = qid2r[q]
        tk = str(tasks[r])
        gs = sorted(gold.get(q, set()))
        prof = prof_map.get(q, {"methods_or_apis": [], "data_source_or_domain": [], "key_terms": []})
        ret_data = {}
        for rname, d_npz, wf in [("Dense", d_den, 1.0), ("SkillSight", d_ss, 2.0)]:
            idx_r, sb, fm, pn, cn = get_row_signals(d_npz, r, rname)
            # Keep union of Top-8 base + Top-10 hybrid (up to 15 candidates)
            ord_b = np.argsort(-sb)[:8].tolist()
            ord_h = np.argsort(-(sb + wf * fm + 0.5 * pn + 0.5 * cn))[:10].tolist()
            keep = []
            for c in ord_b + ord_h:
                if c not in keep:
                    keep.append(c)
            keep = keep[:15]
            items = []
            for c in keep:
                si = int(idx_r[c])
                s_obj = corpus[si]
                sid = skill_ids[si]
                items.append({
                    "skill_id": sid,
                    "name": str(s_obj.get("name", sid))[:120],
                    "description": str(s_obj.get("description", ""))[:240],
                    "true_family": true_family_of(sid),
                    "oof_family": str(oof_fam[si]),
                    "is_gold": sid in gs,
                    "s_base": round(float(sb[c]), 4),
                    "family_oof": float(fm[c]),
                    "func_v3": round(float(pn[c]), 4),
                    "ce_distilled": round(float(cn[c]), 4),
                })
            ret_data[rname] = items
        cases.append({
            "query_id": q,
            "task": tk,
            "query_text": qtext[q][:1800],
            "gold_skills": gs,
            "profile": prof,
            "retrievers": ret_data,
        })

    print("[3/3] Exporting mini-corpus (all 636 non-web skills + 120 web distractors) for live sandbox...", flush=True)
    mini_corpus = []
    web_c = 0
    for si, s_obj in enumerate(corpus):
        sid = skill_ids[si]
        tf = true_family_of(sid)
        if tf == "web":
            if web_c >= 120:
                continue
            web_c += 1
        mini_corpus.append({
            "skill_id": sid,
            "name": str(s_obj.get("name", sid))[:120],
            "description": str(s_obj.get("description", ""))[:260],
            "family": tf,
            "oof_family": str(oof_fam[si]),
        })

    out_path = DEMO / "demo_data.json"
    out_path.write_text(json.dumps({"cases": cases, "mini_corpus": mini_corpus}, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_path} ({out_path.stat().st_size/1024:.1f} KB, {len(cases)} cases, {len(mini_corpus)} sandbox skills)", flush=True)


if __name__ == "__main__":
    main()
