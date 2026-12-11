#!/usr/bin/env python
"""P0-1: Leak-free Query-Side Task Classifier (5-fold OOF) & Soft Domain Match
on both SRA-Bench (5,400 queries) and ToolRet (1,252 queries).

Addresses the review finding that previous Stage 1 `family_match` used the true
query task label t_q (even though skill family was 5-fold OOF predicted).
Computes:
  1. 5-fold OOF TF-IDF + LogisticRegression query task classifier on SRA-Bench
     (input: question text only), confusion matrix, per-task F1/Acc, and checks
     whether task names appear in query texts.
  2. Fully leak-free Stage 1 domain match variants:
     - pred_hard : I[f_hat(s) == t_hat(q)]
     - pred_soft : sum_f P(f | q) * I[f_hat(s) == f]
     - pred_bisoft: sum_f P(f | q) * P(f | s)
     compared against given_tq (I[f_hat(s) == t_q]) and oracle (I[f*(s) == t_q]).
  3. Same 5-fold OOF query task classifier on external benchmark ToolRet (1,252
     queries) across Regime A (Clean) & Regime B (Web-Polluted) for Qwen3-0.6B.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
EXT = BASE / "outputs" / "external_toolret"
LBL = BASE / "标注"
SR = Path(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight"
    r"\复现实验\SkillSight复现\third_party\SR-Agents-main"
)

sys.path.insert(0, str(AUD))
sys.path.insert(0, str(EXT))

from rerank import TASKS, load_corpus, load_instances, minmax_per_row, true_family_of
from val_query_profile_o1 import paired_bootstrap_p, per_query_metrics


def run_sra_bench() -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    print("[P0-1 SRA] Loading corpus & instances...", flush=True)
    corpus = load_corpus(SR)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    true_skill_fam = np.array([true_family_of(s) for s in skill_ids])
    gold, qtext_map = load_instances(SR)

    # Skill-side 5-fold OOF predictions & probabilities
    skill_fam_classes = sorted(set(true_skill_fam.tolist()))
    skill_prob_cache = AUD / "_oof_pred_skill_probs_5fold.npy"
    skill_cls_cache = AUD / "_oof_pred_skill_classes.npy"
    oof_skill_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)

    if skill_prob_cache.exists() and skill_cls_cache.exists():
        oof_skill_probs = np.load(skill_prob_cache)
        skill_classes = np.load(skill_cls_cache, allow_pickle=True).astype(str).tolist()
    else:
        print("[P0-1 SRA] Computing 5-fold OOF skill family probabilities...", flush=True)
        skill_texts = [
            str(s.get("name", "")) + " " + str(s.get("description", "")) + " " + str(s.get("content", ""))[:3000]
            for s in corpus
        ]
        vec_s = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X_s = vec_s.fit_transform(skill_texts)
        clf_s = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)
        skf_s = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        oof_skill_probs = cross_val_predict(clf_s, X_s, true_skill_fam, cv=skf_s, method="predict_proba", n_jobs=1).astype(np.float32)
        skill_classes = sorted(skill_fam_classes)
        np.save(skill_prob_cache, oof_skill_probs)
        np.save(skill_cls_cache, np.array(skill_classes, dtype=object))

    # Load query order from dense_top100_8k.npz (same 5,400 order for both retrievers)
    d_dense = np.load(LBL / "dense_top100_8k.npz", allow_pickle=True)
    qids = [str(q) for q in d_dense["query_ids"]]
    tasks = np.array([str(t) for t in d_dense["tasks"]])
    qtexts = [qtext_map[q] for q in qids]

    # Check lexical leakage of task names inside query texts
    leak_hits = sum(
        any(tk in qt.lower() for tk in TASKS)
        for qt in qtexts
    )
    leak_rate = leak_hits / len(qtexts)

    # 5-fold OOF Query-side task classifier (question text ONLY)
    print("[P0-1 SRA] Training 5-fold OOF query-side task classifier...", flush=True)
    vec_q = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_q = vec_q.fit_transform(qtexts)
    clf_q = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)
    skf_q = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    q_classes = sorted(TASKS)
    oof_q_probs = cross_val_predict(clf_q, X_q, tasks, cv=skf_q, method="predict_proba", n_jobs=1).astype(np.float32)
    oof_q_pred = np.array([q_classes[i] for i in np.argmax(oof_q_probs, axis=1)], dtype=str)

    # Save caches for P0-2 unified evaluation
    np.save(AUD / "_oof_pred_query_tasks_5fold.npy", oof_q_pred)
    np.save(AUD / "_oof_pred_query_probs_5fold.npy", oof_q_probs)
    np.save(AUD / "_oof_pred_query_classes.npy", np.array(q_classes, dtype=object))

    q_acc = float(accuracy_score(tasks, oof_q_pred))
    q_macro_f1 = float(f1_score(tasks, oof_q_pred, average="macro"))
    cm = confusion_matrix(tasks, oof_q_pred, labels=q_classes)
    cm_df = pd.DataFrame(cm, index=[f"true_{c}" for c in q_classes], columns=[f"pred_{c}" for c in q_classes])
    cm_df.to_csv(AUD / "p01_sra_query_clf_confusion.csv", encoding="utf-8-sig")

    rep = classification_report(tasks, oof_q_pred, labels=q_classes, output_dict=True)
    print(f"[P0-1 SRA] Query-side 5-fold OOF Acc={q_acc:.4f}, Macro-F1={q_macro_f1:.4f}, task-name-in-query={leak_hits}/{len(qtexts)} ({leak_rate:.2%})", flush=True)

    # Map skill_classes to q_classes indices
    s_cls_idx = [skill_classes.index(c) for c in q_classes]
    oof_skill_probs_6 = oof_skill_probs[:, s_cls_idx]  # (26262, 6)
    skill_fam_to_6idx = {c: i for i, c in enumerate(q_classes)}
    oof_skill_6idx = np.array([skill_fam_to_6idx.get(f, -1) for f in oof_skill_fam], dtype=np.int32)

    # Evaluate Stage 1 domain variants on Dense & SkillSight (Full 5,400)
    rows = []
    for ret_name, r_npz, wf in [
        ("Dense", LBL / "dense_top100_8k.npz", 1.0),
        ("SkillSight", AUD / "skillsight_top100.npz", 2.0),
    ]:
        d = np.load(r_npz, allow_pickle=True)
        rqids = [str(q) for q in d["query_ids"]]
        assert rqids == qids, f"Query order mismatch in {ret_name}"
        idx = d["indices"].astype(np.int32)
        raw = d["scores"].astype(np.float32)
        s_base = minmax_per_row(raw)

        # 1. Predicted t_q (Hard): I[f_hat(s) == t_hat(q)]
        fam_pred_hard = (oof_skill_fam[idx] == oof_q_pred[:, None]).astype(np.float32)

        # 2. Predicted t_q (Soft): sum_f P(f|q) * I[f_hat(s) == f]
        cand_s6 = oof_skill_6idx[idx]  # (N, 100), -1 for web
        fam_pred_soft = np.zeros_like(s_base, dtype=np.float32)
        valid_m = cand_s6 >= 0
        row_ids = np.broadcast_to(np.arange(len(qids))[:, None], idx.shape)
        fam_pred_soft[valid_m] = oof_q_probs[row_ids[valid_m], cand_s6[valid_m]]

        # 3. Bi-Soft: sum_f P(f|q) * P(f|s)
        cand_sp = oof_skill_probs_6[idx]  # (N, 100, 6)
        fam_pred_bisoft = np.einsum("ij,ikj->ik", oof_q_probs, cand_sp).astype(np.float32)

        # 4. Given t_q (previous Stage 1): I[f_hat(s) == t_q]
        fam_given_tq = (oof_skill_fam[idx] == tasks[:, None]).astype(np.float32)

        # 5. Oracle both: I[f*(s) == t_q]
        fam_oracle = (true_skill_fam[idx] == tasks[:, None]).astype(np.float32)

        m_base = per_query_metrics(s_base, idx, skill_ids, qids, gold)
        m_given = per_query_metrics(s_base + wf * fam_given_tq, idx, skill_ids, qids, gold)

        variants = [
            ("0_base", s_base),
            ("1a_fam_pred_hard (OOF q & s)", s_base + wf * fam_pred_hard),
            ("1b_fam_pred_soft (P(f|q)*I[f(s)])", s_base + wf * fam_pred_soft),
            ("1c_fam_pred_bisoft (P(f|q)*P(f|s))", s_base + wf * fam_pred_bisoft),
            ("1d_fam_given_tq (true t_q, OOF s)", s_base + wf * fam_given_tq),
            ("1e_fam_oracle_both", s_base + wf * fam_oracle),
        ]
        for vname, smat in variants:
            m = per_query_metrics(smat, idx, skill_ids, qids, gold)
            p_b, sig_b = (1.0, "") if vname == "0_base" else paired_bootstrap_p(m["R@10"], m_base["R@10"])
            p_g, sig_g = (1.0, "") if vname.startswith("1d_") else paired_bootstrap_p(m["R@10"], m_given["R@10"])
            rows.append({
                "retriever": ret_name,
                "variant": vname,
                "R@1": float(m["R@1"].mean()),
                "R@5": float(m["R@5"].mean()),
                "R@10": float(m["R@10"].mean()),
                "dR10_vs_base": float((m["R@10"] - m_base["R@10"]).mean()),
                "sig_vs_base": sig_b,
                "dR10_vs_given_tq": float((m["R@10"] - m_given["R@10"]).mean()),
                "sig_vs_given_tq": sig_g,
                "MRR@10": float(m["MRR@10"].mean()),
                "fail@10": float(m["fail@10"].mean()),
            })

    sra_df = pd.DataFrame(rows)
    sra_df.to_csv(AUD / "p01_sra_query_clf_stage1.csv", index=False, encoding="utf-8-sig")
    meta = {
        "q_acc": q_acc,
        "q_macro_f1": q_macro_f1,
        "leak_hits": leak_hits,
        "leak_rate": leak_rate,
        "per_task_rep": {c: {"precision": rep[c]["precision"], "recall": rep[c]["recall"], "f1": rep[c]["f1-score"], "support": int(rep[c]["support"])} for c in q_classes},
    }
    return sra_df, cm_df, meta


def run_toolret() -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    print("[P0-1 ToolRet] Loading ToolRet queries & pools...", flush=True)
    from external_toolret_eval import eval_metrics, load_queries
    from external_toolret_dense import per_query_r1_r5_r10_mrr

    qids, tasks, qtexts, gold = load_queries()
    q_classes = sorted(set(tasks.tolist()))

    vec_q = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_q = vec_q.fit_transform(qtexts)
    clf_q = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)
    skf_q = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    oof_q_probs = cross_val_predict(clf_q, X_q, tasks, cv=skf_q, method="predict_proba", n_jobs=1).astype(np.float32)
    oof_q_pred = np.array([q_classes[i] for i in np.argmax(oof_q_probs, axis=1)], dtype=str)

    np.save(EXT / "_oof_pred_query_tasks_5fold.npy", oof_q_pred)
    np.save(EXT / "_oof_pred_query_probs_5fold.npy", oof_q_probs)
    np.save(EXT / "_oof_pred_query_classes.npy", np.array(q_classes, dtype=object))

    q_acc = float(accuracy_score(tasks, oof_q_pred))
    q_macro_f1 = float(f1_score(tasks, oof_q_pred, average="macro"))
    cm = confusion_matrix(tasks, oof_q_pred, labels=q_classes)
    cm_df = pd.DataFrame(cm, index=[f"true_{c}" for c in q_classes], columns=[f"pred_{c}" for c in q_classes])
    cm_df.to_csv(EXT / "p01_toolret_query_clf_confusion.csv", encoding="utf-8-sig")
    print(f"[P0-1 ToolRet] Query-side 5-fold OOF Acc={q_acc:.4f}, Macro-F1={q_macro_f1:.4f}", flush=True)

    tc = pd.read_parquet(EXT / "tools_code.parquet")
    tw = pd.read_parquet(EXT / "tools_web.parquet")
    code_ids = tc["id"].astype(str).tolist()
    code_fams = np.array([sid.rsplit("_tool_", 1)[0] for sid in code_ids])
    web_ids = tw["id"].astype(str).tolist()
    web_fams = np.array(["web"] * len(web_ids))

    all_rows = np.arange(len(qids), dtype=np.int32)
    fam_to_idx = {c: i for i, c in enumerate(q_classes)}
    rows = []

    for rname, npz_path, oof_path, tids, tfams, wshare in [
        ("RegimeA_CleanCode", EXT / "toolret_qwen3_regimeA_top100.npz", EXT / "_oof_fam_RegimeA_CleanCode.npy", code_ids, code_fams, 0.0),
        ("RegimeB_WebPolluted", EXT / "toolret_qwen3_regimeB_top100.npz", EXT / "_oof_fam_RegimeB_WebPolluted.npy", code_ids + web_ids, np.concatenate([code_fams, web_fams]), len(web_ids) / (len(code_ids) + len(web_ids))),
    ]:
        d = np.load(npz_path, allow_pickle=True)
        idx = d["indices"].astype(np.int32)
        raw = d["scores"].astype(np.float32)
        norm = minmax_per_row(raw)
        pred_sfam = np.load(oof_path, allow_pickle=True).astype(str)

        fam_pred_hard = (pred_sfam[idx] == oof_q_pred[:, None]).astype(np.float32)

        cand_s6 = np.array([fam_to_idx.get(f, -1) for f in pred_sfam], dtype=np.int32)[idx]
        fam_pred_soft = np.zeros_like(norm, dtype=np.float32)
        vm = cand_s6 >= 0
        rids = np.broadcast_to(np.arange(len(qids))[:, None], idx.shape)
        fam_pred_soft[vm] = oof_q_probs[rids[vm], cand_s6[vm]]

        fam_given_tq = (pred_sfam[idx] == tasks[:, None]).astype(np.float32)

        _, _, r10_b, _ = per_query_r1_r5_r10_mrr(norm, idx, tids, qids, gold, all_rows)
        _, _, r10_g, _ = per_query_r1_r5_r10_mrr(norm + 1.0 * fam_given_tq, idx, tids, qids, gold, all_rows)

        for vname, smat in [
            ("0_qwen3_base", norm),
            ("1a_fam_pred_hard (OOF q & s)", norm + 1.0 * fam_pred_hard),
            ("1b_fam_pred_soft (P(f|q)*I[f(s)])", norm + 1.0 * fam_pred_soft),
            ("1c_fam_given_tq (true t_q, OOF s)", norm + 1.0 * fam_given_tq),
        ]:
            _, _, r10_v, _ = per_query_r1_r5_r10_mrr(smat, idx, tids, qids, gold, all_rows)
            m = eval_metrics(np.argsort(-smat, axis=1), all_rows, idx, tids, qids, gold, tfams, tasks)
            _, sig_b = (1.0, "") if vname == "0_qwen3_base" else paired_bootstrap_p(r10_v, r10_b)
            _, sig_g = (1.0, "") if vname.startswith("1c_") else paired_bootstrap_p(r10_v, r10_g)
            rows.append({
                "regime": rname, "web_share": wshare, "variant": vname,
                "R@1": m["R@1"], "R@5": m["R@5"], "R@10": m["R@10"],
                "dR10_vs_base": float((r10_v - r10_b).mean()), "sig_vs_base": sig_b,
                "dR10_vs_given_tq": float((r10_v - r10_g).mean()), "sig_vs_given_tq": sig_g,
                "MRR@10": m["MRR@10"],
            })

    tr_df = pd.DataFrame(rows)
    tr_df.to_csv(EXT / "p01_toolret_qwen3_query_clf_stage1.csv", index=False, encoding="utf-8-sig")
    meta = {"q_acc": q_acc, "q_macro_f1": q_macro_f1}
    return tr_df, cm_df, meta


def main() -> None:
    sra_df, sra_cm, sra_meta = run_sra_bench()
    tr_df, tr_cm, tr_meta = run_toolret()

    md = [
        "# P0-1：无泄漏 Query 侧任务分类器（5-fold OOF）与软概率领域匹配消融",
        "",
        "## 1. SRA-Bench（5,400 条 query）Query 侧 5-fold OOF 任务分类表现",
        "",
        f"- **输入**：仅使用 query 原始问题文本 `question`（零任务元数据；任务名字符串出现在问题文本中的比例为 **{sra_meta['leak_hits']}/5,400 ({sra_meta['leak_rate']:.2%})**）。",
        f"- **5-fold OOF 分类性能**：整体准确率 **{sra_meta['q_acc']:.2%}**，Macro-F1 **{sra_meta['q_macro_f1']:.4f}**。",
        "",
        "| 任务 | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for tk, v in sra_meta["per_task_rep"].items():
        md.append(f"| `{tk}` | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {v['support']} |")

    md += [
        "",
        "### SRA-Bench Stage 1 全盲预测（`OOF q & s`）vs 已知 `t_q` 对照（Full 5,400）",
        "",
        "| 底座 | 领域信号变体 | R@1 | R@5 | R@10 (Δ vs base) | Δ vs given `t_q` | MRR@10 | fail@10 |",
        "|---|---|---:|---:|---|---|---:|---:|",
    ]
    for _, r in sra_df.iterrows():
        db = f"{r['dR10_vs_base']:+.4f} {r['sig_vs_base']}" if r["variant"] != "0_base" else "-"
        dg = f"{r['dR10_vs_given_tq']:+.4f} {r['sig_vs_given_tq']}" if not r["variant"].startswith("1d_") else "-"
        md.append(
            f"| `{r['retriever']}` | `{r['variant']}` | {r['R@1']:.4f} | {r['R@5']:.4f} | "
            f"**{r['R@10']:.4f}** ({db}) | {dg} | {r['MRR@10']:.4f} | {r['fail@10']:.1%} |"
        )

    md += [
        "",
        "## 2. 外部基准 ToolRet（1,252 条 query，Qwen3-Embedding-0.6B）Query 侧 5-fold OOF 对照",
        "",
        f"- **Query 侧 5-fold OOF 分类性能**（6 个子任务）：准确率 **{tr_meta['q_acc']:.2%}**，Macro-F1 **{tr_meta['q_macro_f1']:.4f}**。",
        "",
        "| 候选池 | 领域信号变体 | R@1 | R@5 | R@10 (Δ vs base) | Δ vs given `t_q` | MRR@10 |",
        "|---|---|---:|---:|---|---|---:|",
    ]
    for _, r in tr_df.iterrows():
        db = f"{r['dR10_vs_base']:+.4f} {r['sig_vs_base']}" if r["variant"] != "0_qwen3_base" else "-"
        dg = f"{r['dR10_vs_given_tq']:+.4f} {r['sig_vs_given_tq']}" if not r["variant"].startswith("1c_") else "-"
        md.append(
            f"| `{r['regime']}` | `{r['variant']}` | {r['R@1']:.4f} | {r['R@5']:.4f} | "
            f"**{r['R@10']:.4f}** ({db}) | {dg} | {r['MRR@10']:.4f} |"
        )

    out_md = AUD / "p01_query_task_classifier_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
