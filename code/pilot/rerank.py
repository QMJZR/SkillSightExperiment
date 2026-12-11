#!/usr/bin/env python
"""Unified multi-signal reranking pipeline for LLM Agent Skill Retrieval.

Implements the finalized thesis framework:
    s_final(q, s) = w1 * s_base_norm(q, s)
                  + w2 * s_lex_norm(q, s)
                  + w3 * family_match(q, s)
                  + w4 * func_score(q, s)

Signals
-------
1. s_base_norm  : Per-query min-max normalized base retriever score (Dense or SkillSight).
2. s_lex_norm   : Per-query min-max normalized Okapi BM25 lexical score (corpus-wide IDF).
3. family_match : Out-of-fold 5-fold CV text classifier predicting skill family
                  (1.0 if predicted_family == query_task else 0.0).
                  True skill_id prefix is evaluated only as an Oracle upper bound.
4. func_score   : Code executability indicator (gated to bigcodebench) +
                  explicit constraint matching score (named method / date range / entity).

Fusion methods
--------------
- Linear weighted fusion (weights selected strictly on the 200-query validation split).
- Reciprocal Rank Fusion (RRF, k=60) as a parameter-free comparison baseline.

Evaluation
----------
- Macro R@1, R@5, R@10, Hit@10, fail@10 (overall & per-task) on Full (5,400),
  Holdout (5,200), and Validation (200) splits.
- FVA@5, FVA@10, FVA@100 discoverability cost on the 16 pilot FVA pairs.
- FPER (Functional Pairwise Error Rate, margin = valid - FM) on the E4 17-query set.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

TASKS = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]

STOP_ENT = {
    "The", "This", "What", "Which", "How", "Given", "Using", "Use", "Find", "Patient",
    "Task", "Note", "Your", "Should", "You", "JSON", "CSV", "HTTP", "API", "REST",
    "RESTful", "URL", "HTML", "SQL", "XML", "PDF", "Excel", "Python", "Java",
    "MAP", "MRR", "NDCG", "GPU", "CPU", "BPM", "QT", "BMI",
}

TOKEN_RE = re.compile(r"[a-z0-9_]+")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_corpus(repo_root: Path) -> List[dict]:
    corpus_dir = repo_root / "data" / "bench" / "corpus"
    json_path = corpus_dir / "corpus.json"
    zip_path = corpus_dir / "corpus.json.zip"
    if json_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open("corpus.json") as fh:
                return json.load(fh)
    raise FileNotFoundError(f"Could not find corpus.json or corpus.json.zip in {corpus_dir}")


def load_instances(repo_root: Path) -> Tuple[Dict[str, set], Dict[str, str]]:
    inst_dir = repo_root / "data" / "bench" / "instances"
    gold: Dict[str, set] = {}
    qtext: Dict[str, str] = {}
    for task in TASKS:
        path = inst_dir / f"{task}.json"
        if not path.exists():
            continue
        for item in json.loads(path.read_text(encoding="utf-8")):
            qid = str(item["instance_id"])
            gold[qid] = {str(g) for g in item.get("skill_annotations", [])}
            qtext[qid] = str(item.get("question", ""))
    return gold, qtext


def true_family_of(sid: str) -> str:
    for t in TASKS:
        if sid.startswith(t + "_"):
            return t
    return "web"


# ---------------------------------------------------------------------------
# Signal 1: Base score normalization
# ---------------------------------------------------------------------------

def minmax_per_row(arr: np.ndarray) -> np.ndarray:
    lo = arr.min(axis=1, keepdims=True)
    hi = arr.max(axis=1, keepdims=True)
    denom = hi - lo
    out = np.where(denom > 1e-8, (arr - lo) / np.where(denom > 1e-8, denom, 1.0), 0.5)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Signal 2: Lexical BM25 over Top-K candidates (corpus-wide IDF)
# ---------------------------------------------------------------------------

def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def compute_bm25_topk(
    corpus: Sequence[dict],
    qids: Sequence[str],
    qtext: Dict[str, str],
    idx: np.ndarray,
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    n_docs = len(corpus)
    df: Counter = Counter()
    doc_tfs: List[Counter] = []
    doc_lens = np.zeros(n_docs, dtype=np.float32)

    for i, s in enumerate(corpus):
        txt = (
            str(s.get("name", ""))
            + " "
            + str(s.get("description", ""))
            + " "
            + str(s.get("content", ""))[:3000]
        )
        toks = tokenize(txt)
        doc_lens[i] = len(toks)
        tf = Counter(toks)
        doc_tfs.append(tf)
        df.update(tf.keys())

    avgdl = float(doc_lens.mean()) if n_docs > 0 else 1.0
    idf = {
        term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        for term, freq in df.items()
    }

    n_q, top_m = idx.shape
    bm25 = np.zeros((n_q, top_m), dtype=np.float32)

    for r in range(n_q):
        q_toks = set(tokenize(qtext.get(qids[r], "")))
        if not q_toks:
            continue
        q_terms = [(t, idf[t]) for t in q_toks if t in idf]
        if not q_terms:
            continue
        cand_ids = idx[r]
        for c in range(top_m):
            doc_i = int(cand_ids[c])
            tf_map = doc_tfs[doc_i]
            dl_norm = k1 * (1.0 - b + b * (doc_lens[doc_i] / avgdl))
            sc = 0.0
            for t, t_idf in q_terms:
                f = tf_map.get(t, 0)
                if f > 0:
                    sc += t_idf * (f * (k1 + 1.0)) / (f + dl_norm)
            bm25[r, c] = sc

    return bm25


# ---------------------------------------------------------------------------
# Signal 3: Out-of-fold predicted task family
# ---------------------------------------------------------------------------

def get_oof_predicted_families(
    corpus: Sequence[dict],
    true_fam: np.ndarray,
    cache_path: Optional[Path] = None,
    n_splits: int = 5,
    seed: int = 0,
) -> np.ndarray:
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if len(cached) == len(corpus):
            return cached.astype(str)

    texts = [
        str(s.get("name", ""))
        + " "
        + str(s.get("description", ""))
        + " "
        + str(s.get("content", ""))[:3000]
        for s in corpus
    ]
    vec = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = cross_val_predict(clf, X, true_fam, cv=skf, n_jobs=1).astype(str)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, pred)
    return pred


# ---------------------------------------------------------------------------
# Signal 4: Functional features (Executability + Explicit Constraints)
# ---------------------------------------------------------------------------

def compute_executability_scores(corpus: Sequence[dict]) -> np.ndarray:
    scores = np.zeros(len(corpus), dtype=np.float32)
    for i, skill in enumerate(corpus):
        text = str(skill.get("content", ""))
        blocks = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", text, re.S)
        code = "\n".join(blocks)
        n_def = len(re.findall(r"\bdef\s+\w+\s*\(", text))
        n_import = len(re.findall(r"^\s*(?:import|from)\s+\w+", text, re.M))
        n_stmt = len(
            re.findall(
                r"^\s*(?:[a-zA-Z_][\w\.]*\s*=|return\b|if\b|for\b|with\b)",
                code,
                re.M,
            )
        )
        scores[i] = n_def + n_import + min(n_stmt, 20) / 5.0
    return scores


def extract_named_method(q: str) -> List[str]:
    pats = [
        r"(?:using|use|by|with|apply(?:ing)?)\s+(?:the\s+)?([A-Z][\w'\-]*(?:\s+[A-Z][\w'\-]*){0,3})\s+(?:formula|method|rule|algorithm|theorem)",
        r"\b([A-Z][\w'\-]*(?:\s+[A-Z][\w'\-]*){0,3})'s\s+(?:formula|method|rule)",
    ]
    out: List[str] = []
    for p in pats:
        out += re.findall(p, q)
    seen, res = set(), []
    for x in out:
        k = x.lower()
        if k not in seen:
            seen.add(k)
            res.append(x)
    return res


def has_date_range(q: str) -> bool:
    return bool(
        re.search(r"\bfrom\s+\d{4}-\d{2}-\d{2}\s+to\s+\d{4}-\d{2}-\d{2}", q, re.I)
        or re.search(r"\bbetween\s+\S+\s+and\s+\S+", q, re.I)
        or re.search(r"\bdate range\b", q, re.I)
    )


def extract_entities(q: str) -> List[str]:
    cands = re.findall(r"\b[A-Za-z]*[A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*\b", q)
    out, seen = [], set()
    for c in cands:
        if c in STOP_ENT or len(c) < 4 or len(c) > 20:
            continue
        k = c.lower()
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def extract_constraints(q: str) -> List[Tuple[str, str]]:
    cs: List[Tuple[str, str]] = []
    for m in extract_named_method(q):
        cs.append(("method", m))
    if has_date_range(q):
        cs.append(("range", "multi-day range"))
    for e in extract_entities(q)[:3]:
        cs.append(("entity", e))
    return cs


def compute_constraint_matrix(
    corpus: Sequence[dict],
    qids: Sequence[str],
    qtext: Dict[str, str],
    idx: np.ndarray,
) -> Tuple[np.ndarray, int]:
    skill_full = [
        "\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower()
        for s in corpus
    ]
    skill_head = [
        (str(s.get("name", "")) + " " + str(s.get("description", ""))).lower()
        for s in corpus
    ]
    range_pos_re = re.compile(r"multi-day|multi day|date range|ranges?\b|between dates")
    range_neg_re = re.compile(r"single-day|single day|single-date|single date")

    n_q, top_m = idx.shape
    cmat = np.zeros((n_q, top_m), dtype=np.float32)
    n_triggered = 0

    for r in range(n_q):
        cs = extract_constraints(qtext.get(qids[r], ""))
        if not cs:
            continue
        n_triggered += 1
        inv_n = 1.0 / len(cs)
        cand_ids = idx[r]
        for c in range(top_m):
            di = int(cand_ids[c])
            txt = skill_full[di]
            head = skill_head[di]
            tot = 0.0
            for kind, val in cs:
                if kind == "method":
                    tot += 1.0 if val.lower() in txt else -1.0
                elif kind == "range":
                    if range_pos_re.search(head):
                        tot += 1.0
                    elif range_neg_re.search(head):
                        tot -= 1.0
                else:
                    if val.lower() in txt:
                        tot += 1.0
            cmat[r, c] = tot * inv_n

    return cmat, n_triggered


def load_pred_api_map(jsonl_path: Optional[Path]) -> Dict[str, set]:
    if jsonl_path is None or not jsonl_path.exists():
        return {}
    out: Dict[str, set] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("ok") and isinstance(obj.get("apis"), list):
            out[str(obj["query_id"])] = {str(a).lower() for a in obj["apis"] if a}
    return out


def compute_pred_api_cov_matrix(
    corpus: Sequence[dict],
    qids: Sequence[str],
    idx: np.ndarray,
    pred_api_map: Dict[str, set],
) -> np.ndarray:
    n_q, top_m = idx.shape
    mat = np.zeros((n_q, top_m), dtype=np.float32)
    if not pred_api_map:
        return mat
    all_apis = set().union(*pred_api_map.values())
    ident_re = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
    skill_toks = [
        set(ident_re.findall("\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower())) & all_apis
        for s in corpus
    ]
    for r, qid in enumerate(qids):
        apis = pred_api_map.get(qid)
        if not apis:
            continue
        inv_n = 1.0 / len(apis)
        cand_ids = idx[r]
        for c in range(top_m):
            toks = skill_toks[int(cand_ids[c])]
            if toks:
                mat[r, c] = len(apis & toks) * inv_n
    return mat


# ---------------------------------------------------------------------------
# Fusion & ranking
# ---------------------------------------------------------------------------

def rank_from_scores(score_mat: np.ndarray) -> np.ndarray:
    """Return 1-based rank matrix (shape: N x M) where higher score = rank 1."""
    order = np.argsort(-score_mat, axis=1)
    ranks = np.empty_like(order, dtype=np.int32)
    rows = np.arange(score_mat.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, score_mat.shape[1] + 1, dtype=np.int32)
    return ranks


def rrf_fuse(score_mats: Sequence[np.ndarray], k: int = 60, tie_breaker: Optional[np.ndarray] = None) -> np.ndarray:
    n_q, top_m = score_mats[0].shape
    fused = np.zeros((n_q, top_m), dtype=np.float32)
    eps = 1e-4
    for mat in score_mats:
        if tie_breaker is not None:
            ranks = rank_from_scores(mat + eps * tie_breaker)
        else:
            ranks = rank_from_scores(mat)
        fused += 1.0 / (k + ranks.astype(np.float32))
    return fused


# ---------------------------------------------------------------------------
# Metrics: Macro Recall@K, Hit@K, FVA@K, FPER
# ---------------------------------------------------------------------------

def eval_retrieval(
    order: np.ndarray,
    rows: np.ndarray,
    idx: np.ndarray,
    skill_ids: Sequence[str],
    qids: Sequence[str],
    tasks: np.ndarray,
    gold: Dict[str, set],
) -> dict:
    r1s, r5s, r10s, h10s = [], [], [], []
    per_task: Dict[str, List[float]] = {t: [] for t in TASKS}

    for r in rows:
        gs = gold.get(qids[r], set())
        if not gs:
            continue
        top_idx = idx[r][order[r][:10]]
        s_top1 = {skill_ids[top_idx[0]]}
        s_top5 = {skill_ids[j] for j in top_idx[:5]}
        s_top10 = {skill_ids[j] for j in top_idx[:10]}
        n_g = len(gs)
        r1 = len(gs & s_top1) / n_g
        r5 = len(gs & s_top5) / n_g
        r10 = len(gs & s_top10) / n_g
        r1s.append(r1)
        r5s.append(r5)
        r10s.append(r10)
        h10s.append(1.0 if (gs & s_top10) else 0.0)
        per_task[tasks[r]].append(r10)

    res = {
        "n": int(len(r10s)),
        "R@1": float(np.mean(r1s)) if r1s else float("nan"),
        "R@5": float(np.mean(r5s)) if r5s else float("nan"),
        "R@10": float(np.mean(r10s)) if r10s else float("nan"),
        "H@10": float(np.mean(h10s)) if h10s else float("nan"),
        "fail@10": float(1.0 - np.mean(h10s)) if h10s else float("nan"),
    }
    for t in TASKS:
        res[f"R@10_{t}"] = float(np.mean(per_task[t])) if per_task[t] else float("nan")
    return res


def eval_fva(
    order: np.ndarray,
    idx: np.ndarray,
    qid2row: Dict[str, int],
    sid2idx: Dict[str, int],
    fva_pairs: List[Tuple[str, str]],
) -> dict:
    if not fva_pairs:
        return {}
    ranks = []
    for qid, sid in fva_pairs:
        r = qid2row.get(qid)
        si = sid2idx.get(sid)
        if r is None or si is None:
            continue
        pos = np.where(idx[r][order[r]] == si)[0]
        ranks.append(int(pos[0]) + 1 if len(pos) else 999)
    arr = np.array(ranks, dtype=np.int32)
    return {
        "fva_n": int(len(arr)),
        "FVA@5": float((arr <= 5).mean()),
        "FVA@10": float((arr <= 10).mean()),
        "FVA@100": float((arr <= 100).mean()),
    }


def load_fva_pairs(audit_dir: Path) -> List[Tuple[str, str]]:
    path = audit_dir / "fva_impact_family_prior.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return list(zip(df["query_id"].astype(str), df["skill_id"].astype(str)))


def load_e4_sets(audit_dir: Path, label_dir: Path) -> List[dict]:
    p1 = audit_dir / "pilot500_e4_hardneg_candidates_completed.xlsx"
    p2 = audit_dir / "pilot500_e4_hardneg_expansion_completed.xlsx"
    pk = label_dir / "annotation_pilot_key.csv"
    if not (p1.exists() and p2.exists() and pk.exists()):
        return []
    e4 = pd.concat([pd.read_excel(p1), pd.read_excel(p2)], ignore_index=True)
    e4["fm"] = e4["fm"].astype(str).str.lower().str.strip()
    key = pd.read_csv(pk)
    pair2skill = dict(zip(key["pair_id"].astype(str), key["skill_id"].astype(str)))

    sets = []
    for qid, g in e4.groupby("query_id"):
        fm_rows = g[g["fm"] == "yes"]
        if fm_rows.empty:
            continue
        fm_skills = set(fm_rows["candidate_skill_id"].astype(str))
        valid_skills = set()
        for v in g["valid_pair_ids"].dropna().unique():
            for p in str(v).split(";"):
                p = p.strip()
                if p in pair2skill:
                    valid_skills.add(pair2skill[p])
        valid_skills -= fm_skills
        if fm_skills and valid_skills:
            sets.append({"query_id": str(qid), "fm": fm_skills, "valid": valid_skills})
    return sets


def eval_fper(
    score_mat: np.ndarray,
    idx: np.ndarray,
    qid2row: Dict[str, int],
    sid2idx: Dict[str, int],
    e4_sets: List[dict],
) -> dict:
    """Compute FPER on E4 queries where both FM and valid skills appear in Top-100.

    Margin is defined as valid - FM (negative means FM ranks above valid).
    """
    if not e4_sets:
        return {}
    errs, margins = [], []
    for item in e4_sets:
        r = qid2row.get(item["query_id"])
        if r is None:
            continue
        cand_map = {int(idx[r, c]): float(score_mat[r, c]) for c in range(idx.shape[1])}
        fm_sc = [cand_map[sid2idx[s]] for s in item["fm"] if s in sid2idx and sid2idx[s] in cand_map]
        val_sc = [cand_map[sid2idx[s]] for s in item["valid"] if s in sid2idx and sid2idx[s] in cand_map]
        if not fm_sc or not val_sc:
            continue
        best_fm = max(fm_sc)
        best_val = max(val_sc)
        errs.append(1.0 if best_fm > best_val else 0.0)
        margins.append(best_val - best_fm)
    if not errs:
        return {}
    return {
        "fper_n": int(len(errs)),
        "FPER": float(np.mean(errs)),
        "FPER_err_cnt": int(sum(errs)),
        "FPER_mean_margin": float(np.mean(margins)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_pipeline(
    name: str,
    npz_path: Path,
    corpus: Sequence[dict],
    skill_ids: Sequence[str],
    sid2idx: Dict[str, int],
    gold: Dict[str, set],
    qtext: Dict[str, str],
    true_fam: np.ndarray,
    pred_fam: np.ndarray,
    exec_scores: np.ndarray,
    val_qids: set,
    fva_pairs: List[Tuple[str, str]],
    e4_sets: List[dict],
    pred_api_map: Dict[str, set],
    out_dir: Path,
) -> dict:
    t0 = time.time()
    data = np.load(npz_path, allow_pickle=True)
    qids = [str(q) for q in data["query_ids"]]
    tasks = np.array([str(t) for t in data["tasks"]])
    idx = data["indices"].astype(np.int32)
    raw_scores = data["scores"].astype(np.float32)
    qid2row = {q: i for i, q in enumerate(qids)}

    val_mask = np.array([q in val_qids for q in qids], dtype=bool)
    val_rows = np.where(val_mask)[0]
    holdout_rows = np.where(~val_mask)[0]
    all_rows = np.arange(len(qids))

    # Build the 4 normalized / structured signals
    s_base = minmax_per_row(raw_scores)
    s_bm25_raw = compute_bm25_topk(corpus, qids, qtext, idx)
    s_lex = minmax_per_row(s_bm25_raw)

    fam_match_oof = (pred_fam[idx] == tasks[:, None]).astype(np.float32)
    fam_match_oracle = (true_fam[idx] == tasks[:, None]).astype(np.float32)
    nonweb_oof = (pred_fam[idx] != "web").astype(np.float32)

    bc_mask = (tasks == "bigcodebench")[:, None]
    exec_ind = np.where(bc_mask, (exec_scores[idx] > 0).astype(np.float32), 0.0).astype(np.float32)
    constr_mat, n_constr_q = compute_constraint_matrix(corpus, qids, qtext, idx)
    pred_api_mat = compute_pred_api_cov_matrix(corpus, qids, idx, pred_api_map)
    # Unified functional score: structural executability + explicit constraints + predicted function-level API coverage
    func_v1 = exec_ind + constr_mat
    func_score = exec_ind + constr_mat + pred_api_mat

    # Grid search linear weights strictly on validation split (200 queries)
    best_key = (-1.0, -1.0, 0.0)
    best_w = (1.0, 0.0, 0.0, 0.0)
    w2_grid = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50)
    w3_grid = (0.0, 0.25, 0.50, 1.00, 2.00)
    w4_grid = (0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50)

    for w2 in w2_grid:
        s12 = s_base + w2 * s_lex
        for w3 in w3_grid:
            s123 = s12 + w3 * fam_match_oof
            for w4 in w4_grid:
                sc = s123 + w4 * func_score
                ord_val = np.argsort(-sc[val_rows], axis=1)[:, :10]
                r10s, r5s = [], []
                for pos, r in enumerate(val_rows):
                    gs = gold.get(qids[r], set())
                    if not gs:
                        continue
                    top_i = idx[r][ord_val[pos]]
                    n_g = len(gs)
                    r10s.append(len(gs & {skill_ids[j] for j in top_i[:10]}) / n_g)
                    r5s.append(len(gs & {skill_ids[j] for j in top_i[:5]}) / n_g)
                key = (float(np.mean(r10s)), float(np.mean(r5s)), -(w2 + w3 + w4))
                if key > best_key:
                    best_key = key
                    best_w = (1.0, w2, w3, w4)

    w1, w2_opt, w3_opt, w4_opt = best_w
    # Also tune single-signal weights on validation for clean ablation
    def best_single(sig_mat: np.ndarray, grid: Sequence[float]) -> float:
        bk, bw = (-1.0, -1.0, 0.0), 0.0
        for w in grid:
            sc = s_base + w * sig_mat
            ord_v = np.argsort(-sc[val_rows], axis=1)[:, :10]
            r10s, r5s = [], []
            for pos, r in enumerate(val_rows):
                gs = gold.get(qids[r], set())
                if not gs:
                    continue
                top_i = idx[r][ord_v[pos]]
                r10s.append(len(gs & {skill_ids[j] for j in top_i[:10]}) / len(gs))
                r5s.append(len(gs & {skill_ids[j] for j in top_i[:5]}) / len(gs))
            k_val = (float(np.mean(r10s)), float(np.mean(r5s)), -w)
            if k_val > bk:
                bk, bw = k_val, w
        return bw

    w_lex_only = best_single(s_lex, w2_grid)
    w_fam_only = best_single(fam_match_oof, w3_grid)
    w_nonweb_only = best_single(nonweb_oof, w3_grid)
    w_exec_only = best_single(exec_ind, (0.05, 0.10, 0.20, 0.50))
    w_constr_only = best_single(constr_mat, (0.02, 0.05, 0.08, 0.15, 0.25))
    w_func_only = best_single(func_score, (0.02, 0.05, 0.10, 0.20, 0.50))

    variants: List[Tuple[str, np.ndarray]] = [
        ("0_base", raw_scores),
        (f"1_base+lex(w={w_lex_only})", s_base + w_lex_only * s_lex),
        (f"2_base+exec(w={w_exec_only})", s_base + w_exec_only * exec_ind),
        (f"3_base+constr(w={w_constr_only})", s_base + w_constr_only * constr_mat),
        (f"4_base+func(w={w_func_only})", s_base + w_func_only * func_score),
        (f"5_base+nonweb_oof(w={w_nonweb_only})", s_base + w_nonweb_only * nonweb_oof),
        (f"6_base+family_oof(w={w_fam_only})", s_base + w_fam_only * fam_match_oof),
        (f"7a_base+family_oof+func_v1(w4=0.05)", s_base + w_fam_only * fam_match_oof + 0.05 * func_v1),
        (f"7b_base+family_oof+pred_api(w=0.35)", s_base + w_fam_only * fam_match_oof + 0.35 * pred_api_mat),
        (f"7c_base+family_oof+func_v2(w3={w3_opt},w4={w4_opt})", s_base + w3_opt * fam_match_oof + w4_opt * func_score),
        (f"8_linear_full(w={w1},{w2_opt},{w3_opt},{w4_opt})", w1 * s_base + w2_opt * s_lex + w3_opt * fam_match_oof + w4_opt * func_score),
        ("9_rrf_base+lex", rrf_fuse([s_base, s_lex], k=60)),
        ("10_rrf_4signal", rrf_fuse([s_base, s_lex, fam_match_oof, func_score], k=60, tie_breaker=s_base)),
        (f"11_oracle_family_id(w={w_fam_only})", s_base + w_fam_only * fam_match_oracle),
        (f"12_oracle_family+lex+func", w1 * s_base + w2_opt * s_lex + w3_opt * fam_match_oracle + w4_opt * func_score),
    ]

    records = []
    for vname, sc_mat in variants:
        order = np.argsort(-sc_mat, axis=1)
        fva_m = eval_fva(order, idx, qid2row, sid2idx, fva_pairs)
        fper_m = eval_fper(sc_mat, idx, qid2row, sid2idx, e4_sets)
        for split_name, rows in (("full_5400", all_rows), ("holdout_5200", holdout_rows), ("val_200", val_rows)):
            m = eval_retrieval(order, rows, idx, skill_ids, qids, tasks, gold)
            row = {
                "retriever": name,
                "split": split_name,
                "variant": vname,
                **m,
                **(fva_m if split_name == "full_5400" else {}),
                **(fper_m if split_name == "full_5400" else {}),
            }
            records.append(row)

    df = pd.DataFrame(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"rerank_eval_{name.lower()}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    summary = {
        "retriever": name,
        "npz_path": str(npz_path),
        "elapsed_sec": round(time.time() - t0, 2),
        "n_queries": len(qids),
        "n_val": int(len(val_rows)),
        "n_holdout": int(len(holdout_rows)),
        "n_queries_with_constraints": int(n_constr_q),
        "val_selected_weights": {
            "w1_base": w1,
            "w2_lex": w2_opt,
            "w3_family": w3_opt,
            "w4_func": w4_opt,
            "val_R@10": round(best_key[0], 4),
            "val_R@5": round(best_key[1], 4),
        },
        "csv_path": str(csv_path),
    }
    return {"summary": summary, "df": df}


def format_markdown_report(results: List[dict], oof_acc: float, oof_nonweb_acc: float) -> str:
    lines = [
        "# 多信号重排统一评测报告（`rerank.py`）",
        "",
        "## 1. 信号与实验配置",
        "",
        "- **融合公式**：`s_final = w1 * s_base_norm + w2 * s_lex_norm + w3 * family_match + w4 * func_score`",
        "- **防泄漏设计**：",
        f"  - 领域特征 `family_match` 采用 5-fold 折外预测（Out-of-Fold TF-IDF + LR），全库准确率 **{oof_acc:.2%}**，非 web 技能准确率 **{oof_nonweb_acc:.2%}**；真实 `skill_id` 前缀仅作为 Oracle 上界对照。",
        "  - 线性融合权重 `(w1, w2, w3, w4)` 严格仅在 `validation` 200 条样本上网格搜索，评测同时报告 `full_5400`、`holdout_5200`（严格未见）与 `val_200`。",
        "- **无参对照**：倒数排名融合（RRF, `k=60`）。",
        "",
    ]

    for item in results:
        s = item["summary"]
        df = item["df"]
        lines.append(f"## 2. {s['retriever']} 重排结果")
        lines.append("")
        w = s["val_selected_weights"]
        lines.append(
            f"- 验证集选中权重：`w1={w['w1_base']}, w2(lex)={w['w2_lex']}, w3(family)={w['w3_family']}, w4(func)={w['w4_func']}` "
            f"（Val R@10 = `{w['val_R@10']:.4f}`）；触发显式约束的 query 数：`{s['n_queries_with_constraints']}/{s['n_queries']}`。"
        )
        lines.append("")
        lines.append("### 2.1 全量（5,400）消融与对照表")
        lines.append("")
        lines.append("| 变体 | R@1 | R@5 | R@10 | ΔR@10 | fail@10 | bigcode | toolqa | logic | FVA@5 | FPER |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        sub_full = df[df["split"] == "full_5400"]
        base_r10 = float(sub_full.iloc[0]["R@10"])
        for _, r in sub_full.iterrows():
            delta = float(r["R@10"]) - base_r10
            fva5 = f"{r['FVA@5']:.1%}" if pd.notna(r.get("FVA@5")) else "-"
            fper = f"{r['FPER']:.1%} ({int(r['FPER_err_cnt'])}/{int(r['fper_n'])})" if pd.notna(r.get("FPER")) else "-"
            lines.append(
                f"| `{r['variant']}` | {r['R@1']:.4f} | {r['R@5']:.4f} | **{r['R@10']:.4f}** | "
                f"{delta:+.4f} | {r['fail@10']:.1%} | {r['R@10_bigcodebench']:.3f} | "
                f"{r['R@10_toolqa']:.3f} | {r['R@10_logicbench']:.3f} | {fva5} | {fper} |"
            )

        lines.append("")
        lines.append("### 2.2 严格 Holdout（5,200，排除验证集）主结果")
        lines.append("")
        lines.append("| 变体 | R@1 | R@5 | R@10 | ΔR@10 | fail@10 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        sub_ho = df[df["split"] == "holdout_5200"]
        ho_base = float(sub_ho.iloc[0]["R@10"])
        for _, r in sub_ho.iterrows():
            delta = float(r["R@10"]) - ho_base
            lines.append(
                f"| `{r['variant']}` | {r['R@1']:.4f} | {r['R@5']:.4f} | **{r['R@10']:.4f}** | "
                f"{delta:+.4f} | {r['fail@10']:.1%} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified multi-signal skill reranker")
    ap.add_argument(
        "--repo-root",
        default=r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight\复现实验\SkillSight复现\third_party\SR-Agents-main",
    )
    ap.add_argument("--dense-npz", default=r"C:\Users\22644\Desktop\NLP学习\实验推进\标注\dense_top100_8k.npz")
    ap.add_argument("--skillsight-npz", default=r"C:\Users\22644\Desktop\NLP学习\实验推进\outputs\audit_20261123\skillsight_top100.npz")
    ap.add_argument("--pilot-sample", default=r"C:\Users\22644\Desktop\NLP学习\实验推进\标注\pilot_sample.csv")
    ap.add_argument("--audit-dir", default=r"C:\Users\22644\Desktop\NLP学习\实验推进\outputs\audit_20261123")
    ap.add_argument("--label-dir", default=r"C:\Users\22644\Desktop\NLP学习\实验推进\标注")
    ap.add_argument("--out-dir", default=r"C:\Users\22644\Desktop\NLP学习\实验推进\outputs\audit_20261123")
    ap.add_argument("--bc-pred-apis", default=r"C:\Users\22644\Desktop\NLP学习\实验推进\outputs\audit_20261123\bc_predicted_apis_glm53flash.jsonl")
    ap.add_argument("--retrievers", default="dense,skillsight", help="comma-separated: dense,skillsight")
    args = ap.parse_args()

    repo_root = Path(args.repo_root)
    audit_dir = Path(args.audit_dir)
    label_dir = Path(args.label_dir)
    out_dir = Path(args.out_dir)

    print("[1/4] Loading corpus & instances...")
    corpus = load_corpus(repo_root)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}
    gold, qtext = load_instances(repo_root)

    true_fam = np.array([true_family_of(s) for s in skill_ids])
    print("[2/4] Computing 5-fold OOF predicted task families...")
    cache_path = out_dir / "_oof_pred_families_5fold.npy"
    pred_fam = get_oof_predicted_families(corpus, true_fam, cache_path=cache_path)
    oof_acc = float((pred_fam == true_fam).mean())
    nonweb_mask = true_fam != "web"
    oof_nonweb_acc = float((pred_fam[nonweb_mask] == true_fam[nonweb_mask]).mean())
    print(f"      OOF accuracy={oof_acc:.4f}, non-web accuracy={oof_nonweb_acc:.4f}")

    print("[3/4] Computing corpus executability scores & loading pilot FVA / E4 sets...")
    exec_scores = compute_executability_scores(corpus)
    sample_df = pd.read_csv(args.pilot_sample)
    sample_df["query_id"] = sample_df["query_id"].astype(str)
    val_qids = set(sample_df[sample_df["split"] == "validation"]["query_id"])
    fva_pairs = load_fva_pairs(audit_dir)
    e4_sets = load_e4_sets(audit_dir, label_dir)
    pred_api_map = load_pred_api_map(Path(args.bc_pred_apis) if args.bc_pred_apis else None)
    print(f"      val_qids={len(val_qids)}, fva_pairs={len(fva_pairs)}, e4_sets={len(e4_sets)}, pred_api_qids={len(pred_api_map)}")

    wanted = [x.strip().lower() for x in args.retrievers.split(",") if x.strip()]
    jobs = []
    if "dense" in wanted and Path(args.dense_npz).exists():
        jobs.append(("Dense", Path(args.dense_npz)))
    if "skillsight" in wanted and Path(args.skillsight_npz).exists():
        jobs.append(("SkillSight", Path(args.skillsight_npz)))

    print("[4/4] Running unified multi-signal reranking evaluation...")
    results = []
    for name, npz_path in jobs:
        print(f"  -> Evaluating {name} ({npz_path.name})...")
        res = run_pipeline(
            name=name,
            npz_path=npz_path,
            corpus=corpus,
            skill_ids=skill_ids,
            sid2idx=sid2idx,
            gold=gold,
            qtext=qtext,
            true_fam=true_fam,
            pred_fam=pred_fam,
            exec_scores=exec_scores,
            val_qids=val_qids,
            fva_pairs=fva_pairs,
            e4_sets=e4_sets,
            pred_api_map=pred_api_map,
            out_dir=out_dir,
        )
        results.append(res)
        print("     Done:", json.dumps(res["summary"]["val_selected_weights"]))

    # Save combined CSV, JSON summary, and Markdown report
    all_df = pd.concat([r["df"] for r in results], ignore_index=True)
    all_df.to_csv(out_dir / "rerank_eval_all.csv", index=False, encoding="utf-8-sig")

    meta = {
        "oof_family_acc": oof_acc,
        "oof_nonweb_acc": oof_nonweb_acc,
        "runs": [r["summary"] for r in results],
    }
    (out_dir / "rerank_eval_summary.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = format_markdown_report(results, oof_acc, oof_nonweb_acc)
    (out_dir / "rerank_eval_summary.md").write_text(md, encoding="utf-8")
    print("\nSaved:")
    print(" ", out_dir / "rerank_eval_all.csv")
    print(" ", out_dir / "rerank_eval_summary.md")


if __name__ == "__main__":
    main()
