"""Diagnose API coverage: query imports vs skill body."""
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd

AUD = r"C:\Users\22644\Desktop\NLP学习\实验推进\outputs\audit_20261123"
LBL = r"C:\Users\22644\Desktop\NLP学习\实验推进\标注"
SR = os.path.join(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight\复现实验\SkillSight复现",
    "third_party", "SR-Agents-main",
)
with zipfile.ZipFile(os.path.join(SR, "data", "bench", "corpus", "corpus.json.zip")) as z:
    with z.open("corpus.json") as fh:
        corpus = json.load(fh)
skills = {str(s["skill_id"]): s for s in corpus}

inst = json.loads(open(os.path.join(SR, "data", "bench", "instances", "bigcodebench.json"), encoding="utf-8").read())
qtext = {str(x["instance_id"]): str(x.get("question", "")) for x in inst}
gold = {str(x["instance_id"]): [str(g) for g in x.get("skill_annotations", [])] for x in inst}

IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+([a-zA-Z_][\w\.]*)", re.M)


def modules_of_query(q):
    mods = set()
    for m in IMPORT_RE.finditer(q):
        mods.add(m.group(1).split(".")[0].lower())
    return mods


def skill_text(sid):
    s = skills.get(sid)
    if not s:
        return ""
    return "\n".join(str(s.get(k, "")) for k in ("name", "description", "content")).lower()


def covers(text, mod):
    # require import-like or attribute-like usage to avoid generic word hits
    pats = [rf"\bimport\s+{re.escape(mod)}\b", rf"\bfrom\s+{re.escape(mod)}\b", rf"\b{re.escape(mod)}\."]
    return any(re.search(p, text) for p in pats)


rows = []
n_empty = 0
for qid, q in qtext.items():
    mods = modules_of_query(q)
    if not mods:
        n_empty += 1
        continue
    for sid in gold[qid]:
        text = skill_text(sid)
        cov = sum(1 for m in mods if covers(text, m)) / len(mods)
        rows.append({"qid": qid, "sid": sid, "kind": "gold", "n_mod": len(mods), "cov": cov})

print("queries", len(qtext), "with imports", len(qtext) - n_empty, "empty", n_empty)

# FM api-missing pairs from taxonomy
tax = pd.read_csv(os.path.join(AUD, "fm_taxonomy_pilot75.csv"))
tax = tax[tax["task"] == "bigcodebench"]
key = pd.read_csv(os.path.join(LBL, "annotation_pilot_key.csv"))
key["pair_id"] = key["pair_id"].astype(str)
key["skill_id"] = key["skill_id"].astype(str)
pair2skill = dict(zip(key["pair_id"], key["skill_id"]))
pair2q = dict(zip(key["pair_id"], key["query_id"].astype(str)))

for _, r in tax.iterrows():
    qid = pair2q.get(r["pair_id"])
    sid = pair2skill.get(r["pair_id"])
    if not qid or not sid or qid not in qtext:
        continue
    mods = modules_of_query(qtext[qid])
    if not mods:
        continue
    text = skill_text(sid)
    cov = sum(1 for m in mods if covers(text, m)) / len(mods)
    rows.append({"qid": qid, "sid": sid, "kind": r["fm_type_name"], "n_mod": len(mods), "cov": cov})

df = pd.DataFrame(rows)
print()
print("=== coverage by group ===")
print(df.groupby("kind")["cov"].agg(["count", "mean", "median"]).round(3).to_string())
print()
print("=== coverage distribution ===")
print(df.groupby(["kind", pd.cut(df["cov"], [-0.01, 0.01, 0.5, 0.99, 1.01])]).size().to_string())
df.to_csv(os.path.join(AUD, "api_coverage_diagnose.csv"), index=False, encoding="utf-8-sig")
