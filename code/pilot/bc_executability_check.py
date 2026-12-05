"""Check whether executable-code features separate bigcodebench golds from generic FM skills."""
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


def feats(sid):
    s = skills.get(str(sid))
    if not s:
        return None
    text = str(s.get("content", ""))
    code_blocks = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", text, re.S)
    code = "\n".join(code_blocks)
    n_def = len(re.findall(r"\bdef\s+\w+\s*\(", text))
    n_import = len(re.findall(r"^\s*(?:import|from)\s+\w+", text, re.M))
    n_class = len(re.findall(r"\bclass\s+\w+", text))
    # callable-ish lines inside fences: assignments, calls, control flow
    n_stmt = len(re.findall(r"^\s*(?:[a-zA-Z_][\w\.]*\s*=|return\b|if\b|for\b|with\b)", code, re.M))
    return {
        "chars": len(text),
        "code_chars": len(code),
        "code_ratio": len(code) / max(len(text), 1),
        "n_fence": len(code_blocks),
        "n_def": n_def,
        "n_import": n_import,
        "n_class": n_class,
        "n_stmt": n_stmt,
        "exec_score": n_def + n_import + min(n_stmt, 20) / 5.0,
    }


# pilot key for gold ids and pair->skill
key = pd.read_csv(os.path.join(LBL, "annotation_pilot_key.csv"))
key["pair_id"] = key["pair_id"].astype(str)
pair2skill = dict(zip(key["pair_id"], key["skill_id"].astype(str)))

# bigcodebench golds from pilot
bc = key[key["task"] == "bigcodebench"]
gold_ids = set()
for g in bc["gold_ids"].dropna():
    for x in str(g).split(";"):
        gold_ids.add(x.strip())

# FM pairs from taxonomy
tax = pd.read_csv(os.path.join(AUD, "fm_taxonomy_pilot75.csv"))
tax = tax[tax["task"] == "bigcodebench"].copy()
tax["skill_id"] = tax["pair_id"].map(pair2skill)

print("bigcodebench golds (pilot)", len(gold_ids))
print("bigcodebench FM", len(tax), "by type:", tax["fm_type_name"].value_counts().to_dict())
print()

rows = []
for gid in sorted(gold_ids):
    f = feats(gid)
    if f:
        f["group"] = "gold"
        f["skill_id"] = gid
        rows.append(f)
for _, r in tax.iterrows():
    f = feats(r["skill_id"])
    if f:
        f["group"] = r["fm_type_name"]
        f["skill_id"] = r["skill_id"]
        rows.append(f)

df = pd.DataFrame(rows)
cols = ["group", "n", "chars", "code_ratio", "n_fence", "n_def", "n_import", "n_stmt", "exec_score"]
g = df.groupby("group")[["chars", "code_ratio", "n_fence", "n_def", "n_import", "n_stmt", "exec_score"]].median()
g.insert(0, "n", df.groupby("group").size())
print("=== medians by group ===")
print(g.round(3).to_string())
print()
print("=== gold detail ===")
print(df[df["group"] == "gold"][["skill_id", "code_ratio", "n_def", "n_import", "n_stmt", "exec_score"]].round(3).to_string(index=False))
print()
print("=== FM generic detail ===")
print(df[df["group"] == "泛化说明"][["skill_id", "code_ratio", "n_def", "n_import", "n_stmt", "exec_score"]].round(3).to_string(index=False))
print()
print("=== FM api detail ===")
print(df[df["group"] == "核心 API/用法缺失"][["skill_id", "code_ratio", "n_def", "n_import", "n_stmt", "exec_score"]].round(3).to_string(index=False))

df.to_csv(os.path.join(AUD, "bc_executability_features.csv"), index=False, encoding="utf-8-sig")
