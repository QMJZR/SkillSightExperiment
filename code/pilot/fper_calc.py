import json
import os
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

# 1. skill_id order from corpus.json (same order as npz indices)
with zipfile.ZipFile(CORPUS_ZIP) as z:
    with z.open("corpus.json") as fh:
        corpus = json.load(fh)
skill_ids = [str(s["skill_id"]) for s in corpus]
sid2idx = {s: i for i, s in enumerate(skill_ids)}
print("corpus", len(skill_ids))

# 2. SkillSight top-100
d = np.load(os.path.join(AUD, "skillsight_top100.npz"), allow_pickle=True)
qids = [str(q) for q in d["query_ids"]]
idx = d["indices"]
sc = d["scores"]
qid2row = {q: i for i, q in enumerate(qids)}
print("npz", idx.shape, "queries", len(qid2row))


def ss_score(qid, skill_id):
    row = qid2row.get(qid)
    if row is None:
        return None
    target = sid2idx.get(str(skill_id))
    if target is None:
        return None
    pos = np.where(idx[row] == target)[0]
    if len(pos) == 0:
        return -1.0
    return float(sc[row, pos[0]])


# 3. pilot key: pair_id -> skill_id / dense score
key = pd.read_csv(os.path.join(LBL, "annotation_pilot_key.csv"))
pair2skill = dict(zip(key["pair_id"].astype(str), key["skill_id"].astype(str)))
# dense score is query-specific, so key by (query_id, skill_id)
qs2dense = {
    (str(q), str(s)): float(v)
    for q, s, v in zip(key["query_id"], key["skill_id"], key["score_dense"])
}

# 4. E4 candidates
e4a = pd.read_excel(os.path.join(AUD, "pilot500_e4_hardneg_candidates_completed.xlsx"))
e4b = pd.read_excel(os.path.join(AUD, "pilot500_e4_hardneg_expansion_completed.xlsx"))
e4 = pd.concat([e4a, e4b], ignore_index=True)
e4["fm"] = e4["fm"].astype(str).str.lower().str.strip()
print("e4 rows", len(e4), "fm yes", int((e4["fm"] == "yes").sum()))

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

    fm_dense = [float(x) for x in fm_rows["candidate_score"].tolist()]
    valid_dense = [qs2dense[(qid, p)] for p in valid_skills if (qid, p) in qs2dense]
    if not valid_dense:
        continue

    fm_ss = [ss_score(qid, s) for s in fm_skills]
    valid_ss = [ss_score(qid, s) for s in valid_skills]
    fm_ss = [x for x in fm_ss if x is not None]
    valid_ss = [x for x in valid_ss if x is not None]
    if not fm_ss or not valid_ss:
        continue

    rows.append({
        "query_id": qid,
        "task": g["task"].iloc[0],
        "n_fm": len(fm_skills),
        "n_valid": len(valid_skills),
        "max_fm_dense": max(fm_dense),
        "max_valid_dense": max(valid_dense),
        "max_fm_ss": max(fm_ss),
        "max_valid_ss": max(valid_ss),
        "fm_vals_ss": ";".join(f"{s}:{ss_score(qid, s):.4f}" for s in sorted(fm_skills)),
        "valid_vals_ss": ";".join(f"{s}:{ss_score(qid, s):.4f}" for s in sorted(valid_skills)),
    })

df = pd.DataFrame(rows)
df["err_dense"] = df["max_fm_dense"] > df["max_valid_dense"]
df["err_ss"] = df["max_fm_ss"] > df["max_valid_ss"]
df["margin_dense"] = df["max_valid_dense"] - df["max_fm_dense"]
df["margin_ss"] = df["max_valid_ss"] - df["max_fm_ss"]

out = os.path.join(AUD, "fper_dense_vs_skillsight.csv")
df.to_csv(out, index=False, encoding="utf-8-sig")

print("\n=== queries with both FM and valid:", len(df))
print("\n=== Dense FPER ===")
print(f"{df['err_dense'].sum()}/{len(df)} = {df['err_dense'].mean():.3f}")
print("\n=== SkillSight FPER ===")
print(f"{df['err_ss'].sum()}/{len(df)} = {df['err_ss'].mean():.3f}")
print("\n=== per task ===")
g = df.groupby("task").agg(n=("query_id", "size"), dense=("err_dense", "sum"), ss=("err_ss", "sum"))
g["dense_rate"] = g["dense"] / g["n"]
g["ss_rate"] = g["ss"] / g["n"]
print(g.to_string())
print("\n=== errors ===")
cols = ["query_id", "task", "max_fm_dense", "max_valid_dense", "margin_dense", "max_fm_ss", "max_valid_ss", "margin_ss"]
print(df[df["err_dense"] | df["err_ss"]][cols].to_string(index=False))
print("\nsaved", out)
