#!/usr/bin/env python
"""P8-B2 + A1 Prep:
1. Strict Inductive Query-Side Task Classifier (`Train-1,123` -> `Unseen-4,277`, zero transductive TF-IDF or label leakage).
2. Skill-Corpus Domain Label-Efficiency Curve (0-label prototype, few-shot 10/25 per class, 1%/2%/5%/10%/20% random corpus labeling vs 80% OOF).
3. `Strict-Unseen-4,217` check (excluding all 60 `Pilot-100` queries that fell inside `Unseen-4,277`).
4. Exports `p8_missing_ce_pairs.json.gz` containing EVERY uncached Top-20 `(qid, si)` pair under BOTH `fam_pred_soft` and `fam_inductive` (Dense + SkillSight) so V100 can score them to 100.00% coverage!
5. Checks false-positive `bigcodebench` query predictions for A2 zero-metadata gating.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths_cfg import AUD, BASE, LBL, SR
from prepare_ce_distill_data import head_tail_ce, skill_text_ce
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
from val_query_profile_o1 import TOKEN_RE, paired_bootstrap_p, per_query_metrics, score_profile_match

# Task-definition seed descriptions (0 corpus labels used!) for zero-label skill domain prototype matching
ZERO_LABEL_TASK_PROTOTYPES: Dict[str, str] = {
    "bigcodebench": "python function def import matplotlib pandas numpy scipy sklearn unittest dataframe plot file socket http regex code implementation",
    "champ": "olympiad mathematics competition number theory combinatorics modular arithmetic inequality polynomial prime divisibility sequence proof",
    "logicbench": "formal logic propositional first-order predicate syllogism Modus Ponens Modus Tollens truth table premise conclusion deduction inference",
    "medcalcbench": "clinical medical calculator patient dosage mg/dL creatinine clearance BMI eGFR QTc Wells score CHA2DS2-VASc MELD formula",
    "theoremqa": "scientific theorem physics finance computer science linear algebra calculus eigenvalue theorem equation formula proof",
    "toolqa": "external database table lookup flight coffee yelp airbnb DBLP agenda calendar SQL CSV query dataset record",
    "web": "general web browsing tutorial blog overview news marketing guide generic website article",
}


def main() -> None:
    print("[P8-B2] Loading corpus, instances, and splits...", flush=True)
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    true_sfam = np.array([true_family_of(s) for s in skill_ids])
    gold, qtext_map = load_instances(SR)

    d_den = np.load(LBL / "dense_top100_8k.npz", allow_pickle=True)
    d_ss = np.load(AUD / "skillsight_top100.npz", allow_pickle=True)
    qids_all = [str(q) for q in d_den["query_ids"]]
    tasks_all = np.array([str(t) for t in d_den["tasks"]])
    qtexts_all = [qtext_map[q] for q in qids_all]

    with gzip.open(AUD / "ce_distill_pkg" / "ce_distill_data.json.gz", "rt", encoding="utf-8") as fh:
        pkg = json.load(fh)
    train_set = set(pkg["train_qids"])
    unseen_set = set(pkg["eval_unseen_qids"])
    pilot_set = set(pd.read_csv(LBL / "annotation_pilot_key.csv")["query_id"].astype(str).unique())

    train_idx = np.array([i for i, q in enumerate(qids_all) if q in train_set], dtype=np.int32)
    unseen_idx = np.array([i for i, q in enumerate(qids_all) if q in unseen_set], dtype=np.int32)
    strict_unseen_idx = np.array(
        [i for i, q in enumerate(qids_all) if q in unseen_set and q not in pilot_set],
        dtype=np.int32,
    )

    # ---- 1. Strict Inductive Query Classifier (fit ONLY on Train-1,123) ----
    print("[P8-B2] Fitting strict inductive Pipeline(TF-IDF + LR) ONLY on Train-1,123...", flush=True)
    q_classes = sorted(TASKS)
    sfam_to_6 = {c: i for i, c in enumerate(q_classes)}

    pipe_q = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    X_tr_txt = [qtexts_all[i] for i in train_idx]
    y_tr = tasks_all[train_idx]
    pipe_q.fit(X_tr_txt, y_tr)

    # Ensure column order matches q_classes
    cls_order = [list(pipe_q.classes_).index(c) for c in q_classes]
    ind_probs_unseen = pipe_q.predict_proba([qtexts_all[i] for i in unseen_idx])[:, cls_order].astype(np.float32)

    # For Train-1,123 itself, compute 5-fold OOF strictly inside Train-1,123
    skf_tr = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ind_probs_train = cross_val_predict(pipe_q, X_tr_txt, y_tr, cv=skf_tr, method="predict_proba", n_jobs=1)[:, cls_order].astype(np.float32)

    ind_q_probs_all = np.zeros((len(qids_all), len(q_classes)), dtype=np.float32)
    ind_q_probs_all[train_idx] = ind_probs_train
    ind_q_probs_all[unseen_idx] = ind_probs_unseen
    np.save(AUD / "_inductive_pred_query_probs.npy", ind_q_probs_all)

    y_unseen_true = tasks_all[unseen_idx]
    y_unseen_ind_pred = np.array([q_classes[j] for j in np.argmax(ind_probs_unseen, axis=1)])
    ind_acc = float(accuracy_score(y_unseen_true, y_unseen_ind_pred))
    ind_f1 = float(f1_score(y_unseen_true, y_unseen_ind_pred, average="macro"))

    oof_q_probs = np.load(AUD / "_oof_pred_query_probs_5fold.npy").astype(np.float32)
    y_unseen_oof_pred = np.array([q_classes[j] for j in np.argmax(oof_q_probs[unseen_idx], axis=1)])
    oof_acc_unseen = float(accuracy_score(y_unseen_true, y_unseen_oof_pred))
    oof_f1_unseen = float(f1_score(y_unseen_true, y_unseen_oof_pred, average="macro"))
    print(f"  Query Clf on Unseen-4,277: Inductive(Train-1123 only) Acc={ind_acc:.4%} F1={ind_f1:.4f} | 5-fold OOF Acc={oof_acc_unseen:.4%} F1={oof_f1_unseen:.4f}", flush=True)

    # Check bigcodebench false positives / false negatives for A2 gating
    fp_oof = [qids_all[unseen_idx[k]] for k in range(len(unseen_idx)) if y_unseen_oof_pred[k] == "bigcodebench" and y_unseen_true[k] != "bigcodebench"]
    fn_oof = [qids_all[unseen_idx[k]] for k in range(len(unseen_idx)) if y_unseen_oof_pred[k] != "bigcodebench" and y_unseen_true[k] == "bigcodebench"]
    fp_ind = [qids_all[unseen_idx[k]] for k in range(len(unseen_idx)) if y_unseen_ind_pred[k] == "bigcodebench" and y_unseen_true[k] != "bigcodebench"]
    fn_ind = [qids_all[unseen_idx[k]] for k in range(len(unseen_idx)) if y_unseen_ind_pred[k] != "bigcodebench" and y_unseen_true[k] == "bigcodebench"]
    print(f"  BigCodeBench gating check: OOF FP={len(fp_oof)} FN={len(fn_oof)} | Inductive FP={len(fp_ind)} FN={len(fn_ind)}", flush=True)

    # ---- 2. Skill-Side Label-Efficiency Curve (on 26,262 skills) ----
    print("[P8-B2] Computing skill-corpus label-efficiency curve (0-label prototype -> 80% OOF)...", flush=True)
    skill_texts = [
        str(s.get("name", "")) + " " + str(s.get("description", "")) + " " + str(s.get("content", ""))[:2500]
        for s in corpus
    ]
    vec_unsup = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_s_unsup = vec_unsup.fit_transform(skill_texts)  # Unsupervised corpus TF-IDF (zero skill labels used!)

    # 2a. Zero-label prototype matcher (0 labeled skills)
    proto_classes = sorted(ZERO_LABEL_TASK_PROTOTYPES.keys())
    X_proto = vec_unsup.transform([ZERO_LABEL_TASK_PROTOTYPES[c] for c in proto_classes])
    sim_proto = (X_s_unsup @ X_proto.T).toarray().astype(np.float32)
    # A skill is assigned to a specific task domain only if its max task prototype similarity beats 'web' and exceeds a minimal threshold
    web_col = proto_classes.index("web")
    best_col = np.argmax(sim_proto, axis=1)
    best_sim = sim_proto[np.arange(len(corpus)), best_col]
    proto_pred_sfam = np.array([
        proto_classes[c] if (c != web_col and best_sim[i] >= 0.045 and best_sim[i] > sim_proto[i, web_col] + 0.01) else "web"
        for i, c in enumerate(best_col)
    ])

    oof_sfam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)

    def eval_stage1_with_sfam(sfam_pred: np.ndarray, q_probs_mat: np.ndarray, eval_indices: np.ndarray) -> Dict[str, Tuple[float, float]]:
        s6 = np.array([sfam_to_6.get(str(f), -1) for f in sfam_pred], dtype=np.int32)
        out = {}
        eqids = [qids_all[i] for i in eval_indices]
        for rname, d_npz, wf in [("Dense", d_den, 1.0), ("SkillSight", d_ss, 2.0)]:
            idx = d_npz["indices"][eval_indices].astype(np.int32)
            raw = d_npz["scores"][eval_indices].astype(np.float32)
            sbase = minmax_per_row(raw)
            cs6 = s6[idx]
            fsoft = np.zeros_like(sbase, dtype=np.float32)
            vm = cs6 >= 0
            rids = np.broadcast_to(eval_indices[:, None], idx.shape)
            fsoft[vm] = q_probs_mat[rids[vm], cs6[vm]]
            m = per_query_metrics(sbase + wf * fsoft, idx, skill_ids, eqids, gold)
            out[rname] = (float(m["R@1"].mean()), float(m["R@10"].mean()))
        return out

    # Base (0 domain prior)
    base_res = {}
    for rname, d_npz in [("Dense", d_den), ("SkillSight", d_ss)]:
        idx = d_npz["indices"][unseen_idx].astype(np.int32)
        sbase = minmax_per_row(d_npz["scores"][unseen_idx].astype(np.float32))
        m = per_query_metrics(sbase, idx, skill_ids, [qids_all[i] for i in unseen_idx], gold)
        base_res[rname] = (float(m["R@1"].mean()), float(m["R@10"].mean()))

    curve_rows = []
    # Row 0: Base
    curve_rows.append({
        "setting": "0_No_Domain_Prior (Base)",
        "labeled_skills": 0,
        "corpus_pct": 0.0,
        "non_web_skill_acc": 0.0,
        "Dense_R@1": base_res["Dense"][0],
        "Dense_R@10": base_res["Dense"][1],
        "SkillSight_R@1": base_res["SkillSight"][0],
        "SkillSight_R@10": base_res["SkillSight"][1],
    })
    # Row 1: Zero-label prototype
    non_web_mask = true_sfam != "web"
    res_proto = eval_stage1_with_sfam(proto_pred_sfam, ind_q_probs_all, unseen_idx)
    curve_rows.append({
        "setting": "1_Zero_Label_Task_Prototype (0 skill labels)",
        "labeled_skills": 0,
        "corpus_pct": 0.0,
        "non_web_skill_acc": float(accuracy_score(true_sfam[non_web_mask], proto_pred_sfam[non_web_mask])),
        "Dense_R@1": res_proto["Dense"][0],
        "Dense_R@10": res_proto["Dense"][1],
        "SkillSight_R@1": res_proto["SkillSight"][0],
        "SkillSight_R@10": res_proto["SkillSight"][1],
    })

    # Few-shot per class (10/cls = 70 skills, 25/cls = 175 skills) & uniform corpus % (2%, 5%, 10%, 20%)
    all_s_classes = sorted(set(true_sfam.tolist()))
    seeds = [42, 100, 2026]
    for k_per_cls in [10, 25]:
        d_r1s, d_r10s, s_r1s, s_r10s, nw_accs = [], [], [], [], []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            tr_s_idx = []
            for c in all_s_classes:
                pool = np.where(true_sfam == c)[0]
                tr_s_idx.extend(rng.choice(pool, size=min(k_per_cls, len(pool)), replace=False).tolist())
            tr_s_idx = np.array(sorted(tr_s_idx), dtype=np.int32)
            clf_s = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0)
            clf_s.fit(X_s_unsup[tr_s_idx], true_sfam[tr_s_idx])
            pred_s = clf_s.predict(X_s_unsup)
            # Keep true training labels only? No, evaluate on corpus (train skills are tiny 0.27%/0.67%)
            nw_accs.append(float(accuracy_score(true_sfam[non_web_mask], pred_s[non_web_mask])))
            r_sd = eval_stage1_with_sfam(pred_s, ind_q_probs_all, unseen_idx)
            d_r1s.append(r_sd["Dense"][0]); d_r10s.append(r_sd["Dense"][1])
            s_r1s.append(r_sd["SkillSight"][0]); s_r10s.append(r_sd["SkillSight"][1])
        n_lab = k_per_cls * len(all_s_classes)
        curve_rows.append({
            "setting": f"2_FewShot_{k_per_cls}_per_class ({n_lab} skills, 3 seeds)",
            "labeled_skills": n_lab,
            "corpus_pct": 100.0 * n_lab / len(corpus),
            "non_web_skill_acc": float(np.mean(nw_accs)),
            "Dense_R@1": float(np.mean(d_r1s)),
            "Dense_R@10": float(np.mean(d_r10s)),
            "SkillSight_R@1": float(np.mean(s_r1s)),
            "SkillSight_R@10": float(np.mean(s_r10s)),
        })

    for pct in [0.02, 0.05, 0.10, 0.20]:
        d_r1s, d_r10s, s_r1s, s_r10s, nw_accs = [], [], [], [], []
        n_lab = int(round(pct * len(corpus)))
        for sd in seeds:
            rng = np.random.default_rng(sd)
            # Stratified random subsample at corpus natural prevalence (ensures >=1 sample per class at 2%+)
            tr_s_idx = []
            for c in all_s_classes:
                pool = np.where(true_sfam == c)[0]
                take = max(2, int(round(pct * len(pool))))
                tr_s_idx.extend(rng.choice(pool, size=min(take, len(pool)), replace=False).tolist())
            tr_s_idx = np.array(sorted(tr_s_idx), dtype=np.int32)
            clf_s = LogisticRegression(max_iter=2000, class_weight="balanced")
            clf_s.fit(X_s_unsup[tr_s_idx], true_sfam[tr_s_idx])
            pred_s = clf_s.predict(X_s_unsup)
            ho_nw = non_web_mask & (~np.isin(np.arange(len(corpus)), tr_s_idx))
            nw_accs.append(float(accuracy_score(true_sfam[ho_nw], pred_s[ho_nw])))
            r_sd = eval_stage1_with_sfam(pred_s, ind_q_probs_all, unseen_idx)
            d_r1s.append(r_sd["Dense"][0]); d_r10s.append(r_sd["Dense"][1])
            s_r1s.append(r_sd["SkillSight"][0]); s_r10s.append(r_sd["SkillSight"][1])
        curve_rows.append({
            "setting": f"3_Random_{int(pct*100)}pct_Corpus ({n_lab} skills, 3 seeds)",
            "labeled_skills": n_lab,
            "corpus_pct": 100.0 * pct,
            "non_web_skill_acc": float(np.mean(nw_accs)),
            "Dense_R@1": float(np.mean(d_r1s)),
            "Dense_R@10": float(np.mean(d_r10s)),
            "SkillSight_R@1": float(np.mean(s_r1s)),
            "SkillSight_R@10": float(np.mean(s_r10s)),
        })

    # Inductive Query + 80% OOF Skill, and Full 5-fold OOF Query + 80% OOF Skill
    res_ind_q = eval_stage1_with_sfam(oof_sfam, ind_q_probs_all, unseen_idx)
    res_oof_q = eval_stage1_with_sfam(oof_sfam, oof_q_probs, unseen_idx)
    nw_oof_acc = float(accuracy_score(true_sfam[non_web_mask], oof_sfam[non_web_mask]))
    curve_rows.append({
        "setting": "4_Inductive_Query(1123) + 5fold_OOF_Skill",
        "labeled_skills": int(0.8 * len(corpus)),
        "corpus_pct": 80.0,
        "non_web_skill_acc": nw_oof_acc,
        "Dense_R@1": res_ind_q["Dense"][0],
        "Dense_R@10": res_ind_q["Dense"][1],
        "SkillSight_R@1": res_ind_q["SkillSight"][0],
        "SkillSight_R@10": res_ind_q["SkillSight"][1],
    })
    curve_rows.append({
        "setting": "5_5fold_OOF_Query(5400) + 5fold_OOF_Skill (fam_pred_soft)",
        "labeled_skills": int(0.8 * len(corpus)),
        "corpus_pct": 80.0,
        "non_web_skill_acc": nw_oof_acc,
        "Dense_R@1": res_oof_q["Dense"][0],
        "Dense_R@10": res_oof_q["Dense"][1],
        "SkillSight_R@1": res_oof_q["SkillSight"][0],
        "SkillSight_R@10": res_oof_q["SkillSight"][1],
    })

    df_curve = pd.DataFrame(curve_rows)
    df_curve.to_csv(AUD / "p8_b2_inductive_and_labeleff.csv", index=False, encoding="utf-8-sig")

    # ---- 3. Strict-Unseen-4,217 Check (Unseen-4,277 minus 60 Pilot-100 queries) ----
    exec_scores = compute_executability_scores(corpus)
    pred_api_map = load_pred_api_map(AUD / "bc_predicted_apis_glm53flash.jsonl")
    prof_map: Dict[str, dict] = {}
    for ln in (AUD / "sra5400_query_profiles_glm53flash.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            if o.get("ok") and isinstance(o.get("profile"), dict):
                prof_map[str(o["query_id"])] = o["profile"]
    skill_heads = [(str(s.get("name", "")) + " " + str(s.get("description", ""))).lower() for s in corpus]
    skill_fulls = ["\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower() for s in corpus]
    skill_toks = [set(TOKEN_RE.findall(t)) for t in skill_fulls]
    oof_s6 = np.array([sfam_to_6.get(f, -1) for f in oof_sfam], dtype=np.int32)
    oof_q_pred_all = np.array([q_classes[j] for j in np.argmax(oof_q_probs, axis=1)])

    split_cmp_rows = []
    for sp_name, sp_idx in [("Unseen_4277", unseen_idx), ("Strict_Unseen_4217 (no Pilot-100)", strict_unseen_idx)]:
        sqids = [qids_all[i] for i in sp_idx]
        # Zero-metadata predicted bigcodebench mask (A2 compliant!)
        pred_bc_m = (oof_q_pred_all[sp_idx] == "bigcodebench")[:, None]
        for rname, d_npz, wf in [("Dense", d_den, 1.0), ("SkillSight", d_ss, 2.0)]:
            sidx = d_npz["indices"][sp_idx].astype(np.int32)
            sbase = minmax_per_row(d_npz["scores"][sp_idx].astype(np.float32))
            cs6 = oof_s6[sidx]
            fsoft = np.zeros_like(sbase, dtype=np.float32)
            vm = cs6 >= 0
            rids = np.broadcast_to(sp_idx[:, None], sidx.shape)
            fsoft[vm] = oof_q_probs[rids[vm], cs6[vm]]
            sfam = sbase + wf * fsoft

            exec_ind = np.where(pred_bc_m, (exec_scores[sidx] > 0).astype(np.float32), 0.0).astype(np.float32)
            constr_m, _ = compute_constraint_matrix(corpus, sqids, qtext_map, sidx)
            api_raw = compute_pred_api_cov_matrix(corpus, sqids, sidx, pred_api_map)
            pred_api_m = np.where(pred_bc_m, api_raw, 0.0).astype(np.float32)
            func_v2 = exec_ind + constr_m + pred_api_m

            pmat = np.zeros_like(sbase, dtype=np.float32)
            for r, qid in enumerate(sqids):
                prof = prof_map.get(qid)
                if not prof:
                    continue
                for c in range(sidx.shape[1]):
                    si = int(sidx[r, c])
                    pmat[r, c] = score_profile_match(prof, skill_heads[si], skill_fulls[si], skill_toks[si])
            sv3 = sfam + 0.5 * minmax_per_row(pmat) + 0.15 * func_v2

            for tag, sm in [("0_base", sbase), ("1a_fam_pred_soft", sfam), ("3a_fam_soft+func_v3_zerometa", sv3)]:
                mm = per_query_metrics(sm, sidx, skill_ids, sqids, gold)
                split_cmp_rows.append({
                    "split": sp_name, "n": len(sp_idx), "retriever": rname, "config": tag,
                    "R@1": float(mm["R@1"].mean()), "R@5": float(mm["R@5"].mean()),
                    "R@10": float(mm["R@10"].mean()), "MRR@10": float(mm["MRR@10"].mean()),
                })
    df_sp = pd.DataFrame(split_cmp_rows)
    df_sp.to_csv(AUD / "p8_b2_strict_unseen4217_check.csv", index=False, encoding="utf-8-sig")

    # ---- 4. Collect ALL missing CE Top-20 pairs for A1 100.00% V100 completion ----
    ce_b = np.load(AUD / "ce_distill_pkg" / "ce_bge_base_unseen4200_scores.npz", allow_pickle=True)
    cached_b = {(str(q), int(si)) for q, si in zip(ce_b["qids"], ce_b["sis"])}
    ce_m = np.load(AUD / "ce_distill_pkg" / "ce_bge_v2_m3_unseen4200_scores.npz", allow_pickle=True)
    cached_m = {(str(q), int(si)) for q, si in zip(ce_m["qids"], ce_m["sis"])}
    already_both = cached_b & cached_m

    needed_pairs: Set[Tuple[str, int]] = set()
    for q_probs_mat in (oof_q_probs, ind_q_probs_all):
        for d_npz, wf in [(d_den, 1.0), (d_ss, 2.0)]:
            sidx = d_npz["indices"][unseen_idx].astype(np.int32)
            sbase = minmax_per_row(d_npz["scores"][unseen_idx].astype(np.float32))
            cs6 = oof_s6[sidx]
            fsoft = np.zeros_like(sbase, dtype=np.float32)
            vm = cs6 >= 0
            rids = np.broadcast_to(unseen_idx[:, None], sidx.shape)
            fsoft[vm] = q_probs_mat[rids[vm], cs6[vm]]
            ord1 = np.argsort(-(sbase + wf * fsoft), axis=1)[:, :20]
            for r, gi in enumerate(unseen_idx):
                qid = qids_all[int(gi)]
                for c in ord1[r]:
                    pair = (qid, int(sidx[r, int(c)]))
                    if pair not in already_both:
                        needed_pairs.add(pair)

    needed_list = sorted(needed_pairs)
    q_texts_miss = {q: head_tail_ce(qtext_map[q]) for q, _ in needed_list}
    s_texts_miss = {str(si): skill_text_ce(corpus[si]) for _, si in needed_list}
    miss_pkg = {
        "pairs": [{"qid": q, "si": si} for q, si in needed_list],
        "q_texts": q_texts_miss,
        "s_texts": s_texts_miss,
    }
    miss_path = AUD / "ce_distill_pkg" / "p8_missing_ce_pairs.json.gz"
    with gzip.open(miss_path, "wt", encoding="utf-8") as fh:
        json.dump(miss_pkg, fh, ensure_ascii=False)
    print(f"[P8-A1 Prep] Exported {len(needed_list)} unique missing CE pairs -> {miss_path}", flush=True)

    # Write B2 Markdown summary
    md = [
        "# P8-B2：严格归纳式（Inductive）分类器、技能库低标注率曲线与 `Strict-Unseen-4,217` 核验报告",
        "",
        "## 1. 严格归纳式 Query 任务分类器（仅用 `Train-1,123` 拟合词表与权重）vs 5-fold OOF",
        "",
        f"- **严格归纳式（`Train-1,123` → `Unseen-4,277`，零测试集词表/IDF/样本接触）**：准确率 **`{ind_acc:.2%}`**，Macro-F1 **`{ind_f1:.4f}`**（`bigcodebench` 误报 `FP={len(fp_ind)}`, 漏报 `FN={len(fn_ind)}`）",
        f"- **全量 5-fold OOF（`Unseen-4,277` 子集）**：准确率 **`{oof_acc_unseen:.2%}`**，Macro-F1 **`{oof_f1_unseen:.4f}`**（`bigcodebench` `FP={len(fp_oof)}`, `FN={len(fn_oof)}`）",
        "",
        "## 2. 技能库领域标注效率学习曲线（`Unseen-4,277`，全程配对严格归纳式 Query 分类器）",
        "",
        "| 技能侧监督设定 | 标注技能数 | 占全库比例 | 非 Web 技能分类准确率 | Dense R@1 | **Dense R@10** | SkillSight R@1 | **SkillSight R@10** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_curve.iterrows():
        md.append(
            f"| `{r['setting']}` | {int(r['labeled_skills'])} | {r['corpus_pct']:.2f}% | {r['non_web_skill_acc']:.2%} | "
            f"{r['Dense_R@1']:.4f} | **{r['Dense_R@10']:.4f}** | {r['SkillSight_R@1']:.4f} | **{r['SkillSight_R@10']:.4f}** |"
        )

    md += [
        "",
        "## 3. 剔除 60 条 `Pilot-100` 交集后的 `Strict-Unseen-4,217` 无偏核验（含 A2 零元数据门控）",
        "",
        "| 底座 | 配置 | `Unseen-4,277` R@1 / R@10 | `Strict-Unseen-4,217` R@1 / R@10 | 差值 ΔR@10 |",
        "|---|---|---|---|---:|",
    ]
    for rname in ["Dense", "SkillSight"]:
        for cfg in ["0_base", "1a_fam_pred_soft", "3a_fam_soft+func_v3_zerometa"]:
            ra = df_sp[(df_sp["split"] == "Unseen_4277") & (df_sp["retriever"] == rname) & (df_sp["config"] == cfg)].iloc[0]
            rb = df_sp[(df_sp["split"].str.startswith("Strict_Unseen_4217")) & (df_sp["retriever"] == rname) & (df_sp["config"] == cfg)].iloc[0]
            md.append(
                f"| `{rname}` | `{cfg}` | {ra['R@1']:.4f} / **{ra['R@10']:.4f}** | "
                f"{rb['R@1']:.4f} / **{rb['R@10']:.4f}** | {(rb['R@10']-ra['R@10'])*100:+.2f}pp |"
            )

    out_md = AUD / "p8_b2_inductive_and_labeleff_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
