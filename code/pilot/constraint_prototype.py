"""Prototype: constraint-aware rescoring on the E4 17-query set.

Rules are generic (named method / date-range granularity / entity mention),
not hand-written for individual queries.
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
print("corpus", len(skills))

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
    """Name + description only. Content often mentions concepts it does not support."""
    s = skills.get(str(sid))
    if not s:
        return ""
    return (str(s.get("name", "")) + " " + str(s.get("description", ""))).lower()


def extract_named_method(q):
    pats = [
        r"(?:using|use|by|with|apply(?:ing)?)\s+(?:the\s+)?([A-Z][\w'\-]*(?:\s+[A-Z][\w'\-]*){0,3})\s+(?:formula|method|rule|algorithm|theorem)",
        r"\b([A-Z][\w'\-]*(?:\s+[A-Z][\w'\-]*){0,3})'s\s+(?:formula|method|rule)",
    ]
    out = []
    for p in pats:
        out += re.findall(p, q)
    # dedupe, keep original case
    seen, res = set(), []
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
    for e in extract_entities(q)[:3]:
        cs.append(("entity", e))
    return cs


def constraint_score(q, sid):
    cs = constraints(q)
    if not cs:
        return 0.0, []
    text = skill_text(sid)
    head = skill_head(sid)
    total, detail = 0.0, []
    for kind, val in cs:
        if kind == "method":
            ok = val.lower() in text
            total += 1.0 if ok else -1.0
        elif kind == "range":
            if re.search(r"multi-day|multi day|date range|ranges?\b|between dates", head):
                total += 1.0
            elif re.search(r"single-day|single day|single-date|single date", head):
                total -= 1.0
        else:
            if val.lower() in text:
                total += 1.0
        detail.append((kind, val, round(total, 3)))
    return total / len(cs), detail


# ---- load FPER table and rebuild FM/valid sets ----
df = pd.read_csv(os.path.join(AUD, "fper_dense_vs_skillsight.csv"))
e4a = pd.read_excel(os.path.join(AUD, "pilot500_e4_hardneg_candidates_completed.xlsx"))
e4b = pd.read_excel(os.path.join(AUD, "pilot500_e4_hardneg_expansion_completed.xlsx"))
e4 = pd.concat([e4a, e4b], ignore_index=True)
e4["fm"] = e4["fm"].astype(str).str.lower().str.strip()

key = pd.read_csv(os.path.join(LBL, "annotation_pilot_key.csv"))
pair2skill = dict(zip(key["pair_id"].astype(str), key["skill_id"].astype(str)))
qs2dense = {(str(q), str(s)): float(v) for q, s, v in zip(key["query_id"], key["skill_id"], key["score_dense"])}

rows = []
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
    if not valid_skills:
        continue
    qtext = str(g["query"].iloc[0])
    fm_scores = {
        str(row["candidate_skill_id"]): float(row["candidate_score"])
        for _, row in fm_rows.iterrows()
        if pd.notna(row.get("candidate_score"))
    }
    valid_scores = {s: qs2dense.get((qid, s)) for s in valid_skills}
    valid_scores = {k: v for k, v in valid_scores.items() if v is not None}
    if not fm_scores or not valid_scores:
        continue
    rows.append({
        "query_id": qid,
        "task": g["task"].iloc[0],
        "query": qtext,
        "fm": fm_scores,
        "valid": valid_scores,
    })

print("queries", len(rows))
print()

LAM = 0.08
res = []
for r in rows:
    cs = constraints(r["query"])
    best_fm = max(r["fm"].values())
    best_valid = max(r["valid"].values())
    adj = {}
    for sid, s in {**r["fm"], **r["valid"]}.items():
        c, detail = constraint_score(r["query"], sid)
        adj[sid] = s + LAM * c
    adj_fm = max(adj[s] for s in r["fm"])
    adj_valid = max(adj[s] for s in r["valid"])
    res.append({
        "query_id": r["query_id"],
        "task": r["task"],
        "n_constraints": len(cs),
        "constraints": ";".join(f"{k}:{v}" for k, v in cs),
        "dense_err": best_fm > best_valid,
        "adj_err": adj_fm > adj_valid,
        "dense_margin": best_valid - best_fm,
        "adj_margin": adj_valid - adj_fm,
        "fm_cs": ";".join(f"{s}:{constraint_score(r['query'], s)[0]:.2f}" for s in r["fm"]),
        "valid_cs": ";".join(f"{s}:{constraint_score(r['query'], s)[0]:.2f}" for s in r["valid"]),
    })

out = pd.DataFrame(res)
out.to_csv(os.path.join(AUD, "constraint_rescore_prototype.csv"), index=False, encoding="utf-8-sig")

print("=== constraint extraction ===")
for _, x in out.iterrows():
    if x["n_constraints"] > 0:
        print(f"{x['query_id']:24s} {x['constraints']}")
print()
print("=== FPER ===")
print(f"Dense      : {out['dense_err'].sum()}/{len(out)} = {out['dense_err'].mean():.3f}")
print(f"+constraint: {out['adj_err'].sum()}/{len(out)} = {out['adj_err'].mean():.3f}")
print()
print("=== changed cases ===")
ch = out[out["dense_err"] != out["adj_err"]]
print(ch[["query_id", "dense_margin", "adj_margin", "constraints", "fm_cs", "valid_cs"]].to_string(index=False))
print()
print("=== all with constraints ===")
print(out[out["n_constraints"] > 0][["query_id", "dense_margin", "adj_margin", "dense_err", "adj_err"]].to_string(index=False))
print()
print("=== detail ===")
print(out[["query_id", "n_constraints", "dense_margin", "adj_margin", "fm_cs", "valid_cs"]].to_string(index=False))
