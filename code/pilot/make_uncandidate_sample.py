import os

import pandas as pd

L = r"C:\Users\22644\Desktop\NLP学习\实验推进\标注"
SEED = 20261206
TARGET = 21

cand = pd.read_csv(os.path.join(L, "validation_fm_candidates.csv"))
cand["query_id"] = cand["query_id"].astype(str)
cand_q = set(cand["query_id"])

sample = pd.read_csv(os.path.join(L, "pilot_sample.csv"))
sample["query_id"] = sample["query_id"].astype(str)
val_fail = sample[(sample["split"] == "validation") & (sample["stratum"] == "fail")]
no_cand = val_fail[~val_fail["query_id"].isin(cand_q)].copy()

# proportional allocation, at least 1 per task
total = len(no_cand)
alloc = {}
for t, g in no_cand.groupby("task"):
    n = max(1, round(len(g) / total * TARGET))
    alloc[t] = min(n, len(g))
# trim / pad to TARGET
while sum(alloc.values()) > TARGET:
    t = max(alloc, key=lambda k: alloc[k] - len(no_cand[no_cand["task"] == k]) / total * TARGET)
    if alloc[t] > 1:
        alloc[t] -= 1
    else:
        break
print("allocation", alloc, "sum", sum(alloc.values()))

picked = []
for t, n in alloc.items():
    pool = no_cand[no_cand["task"] == t].sort_values("query_id")
    picked.append(pool.sample(n=n, random_state=SEED))
sel = pd.concat(picked).reset_index(drop=True)
print("picked queries", len(sel))

# pull all 5 pairs for these queries
blind = pd.read_csv(os.path.join(L, "annotation_validation.csv"))
key = pd.read_csv(os.path.join(L, "annotation_validation_key.csv"))
key["pair_id"] = key["pair_id"].astype(str).str.strip()
key["query_id"] = key["query_id"].astype(str)
key["rank_dense"] = key["rank_dense"].astype(int)
blind["pair_id"] = blind["pair_id"].astype(str).str.strip()

df = blind.merge(key[["pair_id", "query_id", "task", "skill_id", "rank_dense", "is_gold"]],
                 on="pair_id", how="left")
df = df[df["query_id"].isin(set(sel["query_id"]))].copy()
df = df.sort_values(["task", "query_id", "rank_dense"])

out_cols = ["pair_id", "query_id", "task", "rank_dense", "skill_name", "query",
            "reference_answer", "skill_description", "skill_snippet",
            "human_status", "human_sem", "missing_type", "fm", "notes"]
for c in out_cols:
    if c not in df.columns:
        df[c] = ""
out = df[out_cols].copy()

xlsx = os.path.join(L, "validation_uncandidate_sample.xlsx")
csv = os.path.join(L, "validation_uncandidate_sample.csv")
out.to_excel(xlsx, index=False)
out.to_csv(csv, index=False, encoding="utf-8-sig")
print("pairs", len(out), "queries", out["query_id"].nunique())
print(out.groupby("task")["query_id"].nunique().to_string())
print("wrote", xlsx)
