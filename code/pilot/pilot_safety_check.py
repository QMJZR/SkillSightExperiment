"""Safety check: apply constraint rescoring to the pilot 500 pairs.

Question: does the intervention stay sparse and only touch near-tie queries?
We only have Dense top-5 per query, so rank change is measured inside that window.
"""
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd

BASE = r"C:\Users\22644\Desktop\NLP学习\实验推进"
AUD = os.path.join(BASE, "outputs", "audit_20261123")
LBL = os.path.join(BASE, "标注")
CORPUS_ZIP = os.path.join(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight\复现实验\SkillSight复现",
    "third_party", "SR-Agents-main", "data", "bench", "corpus", "corpus.json.zip",
)

with zipfile.ZipFile(CORPUS_ZIP) as z:
    with z.open("corpus.json") as fh:
        corpus = json.load(fh)
skills = {str(s["skill_id"]): s for s in corpus}

STOP_ENT = {
    "The", "This", "What", "Which", "How", "Given", "Using", "Use", "Find", "Patient",
    "Task", "Note", "Your", "Should", "You", "JSON", "CSV", "HTTP", "API", "REST",
    "RESTful", "URL", "HTML", "SQL", "XML", "PDF", "Excel", "Python", "Java",
    "MAP", "MRR", "NDCG", "GPU", "CPU", "BPM", "QT", "BMI",
}


def skill_text(sid):
    s = skills.get(str(sid))
    if not s:
        return ""
    return "\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower()


def skill_head(sid):
    s = skills.get(str(sid))
    if not s:
        return ""
    return (str(s.get("name", "")) + " " + str(s.get("description", ""))).lower()


def extract_named_method(q):
    pats = [
        r"(?:using|use|by|with|apply(?:ing)?)\s+(?:the\s+)?([A-Z][\w'\-]*(?:\s+[A-Z][\w'\-]*){0,3})\s+(?:formula|method|rule|algorithm|theorem)",
        r"\b([A-Z][\w'\-]*(?:\s+[A-Z][\w'\-]*){0,3})'s\s+(?:formula|method|rule)",
    ]
    out, seen, res = [], set(), []
    for p in pats:
        out += re.findall(p, q)
    for x in out:
        k = x.lower()
        if k not in seen:
            seen.add(k)
            res.append(x)
    return res


def has_date_range(q):
    return bool(
        re.search(r"\bfrom\s+\d{4}-\d{2}-\d{2}\s+to\s+\d{4}-\d{2}-\d{2}", q, re.I)
        or re.search(r"\bbetween\s+\S+\s+and\s+\S+", q, re.I)
        or re.search(r"\bdate range\b", q, re.I)
    )


def extract_entities(q):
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


def constraints(q):
    cs = []
    for m in extract_named_method(q):
        cs.append(("method", m))
    if has_date_range(q):
        cs.append(("range", "multi-day range"))
    # entity constraints are disabled: generic API names (DataFrame, ValueError,
    # CountVectorizer) were being extracted as entities and caused 11/100
    # spurious reorderings in the safety check. Only hard constraints stay.
    return cs


def constraint_score(q, sid):
    cs = constraints(q)
    if not cs:
        return 0.0
    text = skill_text(sid)
    head = skill_head(sid)
    total = 0.0
    for kind, val in cs:
        if kind == "method":
            total += 1.0 if val.lower() in text else -1.0
        elif kind == "range":
            if re.search(r"multi-day|multi day|date range|ranges?\b|between dates", head):
                total += 1.0
            elif re.search(r"single-day|single day|single-date|single date", head):
                total -= 1.0
        else:
            if val.lower() in text:
                total += 1.0
    return total / len(cs)


# ---- pilot data ----
sample = pd.read_csv(os.path.join(LBL, "pilot_sample.csv"))
pilot = sample[sample["split"] == "pilot"].copy()
qtext = dict(zip(pilot["query_id"].astype(str), pilot["query"].astype(str)))
print("pilot queries", len(pilot))

key = pd.read_csv(os.path.join(LBL, "annotation_pilot_key.csv"))
key["query_id"] = key["query_id"].astype(str)
key["skill_id"] = key["skill_id"].astype(str)

LAM = 0.08
pair_rows = []
query_rows = []

for qid, g in key.groupby("query_id"):
    q = qtext.get(qid)
    if q is None:
        continue
    g = g.sort_values("rank_dense")
    cs = constraints(q)
    scores = g["score_dense"].astype(float).to_numpy()
    sids = g["skill_id"].tolist()
    cvals = np.array([constraint_score(q, s) for s in sids])
    adj = scores + LAM * cvals

    for i, sid in enumerate(sids):
        pair_rows.append({
            "query_id": qid,
            "task": g["task"].iloc[0],
            "skill_id": sid,
            "rank_dense": int(g["rank_dense"].iloc[i]),
            "score_dense": float(scores[i]),
            "constraint_score": float(cvals[i]),
            "score_adj": float(adj[i]),
            "n_constraints": len(cs),
            "constraint_types": ";".join(f"{k}:{v}" for k, v in cs),
        })

    orig_order = np.argsort(-scores, kind="stable")
    adj_order = np.argsort(-adj, kind="stable")
    top1_changed = sids[orig_order[0]] != sids[adj_order[0]]
    order_changed = not np.array_equal(orig_order, adj_order)
    margin12 = float(scores[orig_order[0]] - scores[orig_order[1]]) if len(scores) > 1 else float("nan")

    query_rows.append({
        "query_id": qid,
        "task": g["task"].iloc[0],
        "n_constraints": len(cs),
        "constraint_types": ";".join(f"{k}:{v}" for k, v in cs),
        "has_nonzero_cs": bool(np.any(cvals != 0)),
        "top1_changed": top1_changed,
        "order_changed": order_changed,
        "margin_1_2": margin12,
        "orig_top1": sids[orig_order[0]],
        "adj_top1": sids[adj_order[0]],
    })

pairs = pd.DataFrame(pair_rows)
queries = pd.DataFrame(query_rows)
pairs.to_csv(os.path.join(AUD, "pilot_safety_pairs.csv"), index=False, encoding="utf-8-sig")
queries.to_csv(os.path.join(AUD, "pilot_safety_queries.csv"), index=False, encoding="utf-8-sig")

print()
print("=== pair level ===")
print("pairs", len(pairs))
print("pairs with nonzero constraint score", int((pairs["constraint_score"] != 0).sum()))
print("pairs with any constraint", int((pairs["n_constraints"] > 0).sum()))

print()
print("=== query level ===")
print("queries", len(queries))
print("queries with any constraint", int((queries["n_constraints"] > 0).sum()))
print("queries with nonzero constraint score", int(queries["has_nonzero_cs"].sum()))
print("queries with order changed", int(queries["order_changed"].sum()))
print("queries with top1 changed", int(queries["top1_changed"].sum()))

print()
print("=== constraint type distribution (queries) ===")
types = []
for t in queries["constraint_types"].fillna(""):
    for part in t.split(";"):
        if part:
            types.append(part.split(":")[0])
print(pd.Series(types).value_counts().to_string())

print()
print("=== changed queries ===")
ch = queries[queries["order_changed"]]
if ch.empty:
    print("none")
else:
    print(ch[["query_id", "task", "constraint_types", "margin_1_2", "orig_top1", "adj_top1"]].to_string(index=False))

print()
print("=== margin distribution by change status ===")
print(queries.groupby("order_changed")["margin_1_2"].describe()[["count", "mean", "50%", "min", "max"]].to_string())
