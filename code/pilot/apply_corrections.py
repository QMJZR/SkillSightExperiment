import os

import pandas as pd

L = r"C:\Users\22644\Desktop\NLP学习\实验推进\标注"
P = r"C:\Users\22644\Desktop\skillret_标注_144\skillret_标注_144\标注表_144_已标注.xlsx"

lab = pd.read_excel(P, sheet_name="标注表")
lab["pair_id"] = lab["pair_id"].astype(str).str.strip()

FIX = {
    "Q004C": "generic: only plugin overview, def=0 fence=0",
    "Q024B": "generic: csv advice, def=0",
    "Q024C": "external CLI only, no task_func code",
    "Q010C": "ToolQA db vs live Yelp API, source mismatch",
    "Q152A": "ToolQA db vs Hotels.com site, source mismatch",
}

for pid, why in FIX.items():
    m = lab["pair_id"] == pid
    lab.loc[m, "human_status"] = "invalid"
    lab.loc[m, "human_sem"] = 2
    lab.loc[m, "missing_type"] = "core"
    lab.loc[m, "fm"] = "yes"
    old = lab.loc[m, "notes"].astype(str).iloc[0]
    lab.loc[m, "notes"] = old + f" | corrected: {why}"

lab["h_fm"] = lab["fm"].astype(str).str.strip().str.lower()
lab["h_status"] = lab["human_status"].astype(str).str.strip().str.lower()

cand = pd.read_csv(os.path.join(L, "validation_fm_candidates.csv"))
cand["pair_id"] = cand["pair_id"].astype(str).str.strip()
cand["query_id"] = cand["query_id"].astype(str)
sample = pd.read_csv(os.path.join(L, "pilot_sample.csv"))
sample["query_id"] = sample["query_id"].astype(str)
val = sample[sample["split"] == "validation"]
q2s = dict(zip(val["query_id"], val["stratum"]))
q2t = dict(zip(val["query_id"], val["task"]))

df = lab.merge(cand[["pair_id", "query_id", "task", "rank_dense"]], on="pair_id", how="left", suffixes=("", "_c"))
df["stratum"] = df["query_id"].map(q2s)
df["task"] = df["task"].fillna(df["query_id"].map(q2t))

print("=== after correction ===")
print("status:", df["h_status"].value_counts().to_dict())
print("fm:", df["h_fm"].value_counts().to_dict())
print()

fm = df[df["h_fm"] == "yes"]
print("FM pairs:", len(fm), "queries:", fm["query_id"].nunique())
for s in ["fail", "success"]:
    qs = set(val[val["stratum"] == s]["query_id"])
    q_fm = set(fm[fm["stratum"] == s]["query_id"])
    r1 = set(fm[(fm["stratum"] == s) & (fm["rank_dense"] == 1)]["query_id"])
    r2 = set(fm[(fm["stratum"] == s) & (fm["rank_dense"] <= 2)]["query_id"])
    print(f"  {s:8s} total={len(qs):3d}  FM_present={len(q_fm):3d} ({len(q_fm)/len(qs):.1%})  "
          f"FM@rank1={len(r1):3d} ({len(r1)/len(qs):.1%})  FM@rank<=2={len(r2):3d} ({len(r2)/len(qs):.1%})")

print()
print("=== FM by task (fail) ===")
print(fm[fm["stratum"] == "fail"].groupby("task").size().to_string())

out = os.path.join(r"C:\Users\22644\Desktop\NLP学习\实验推进\outputs\audit_20261123", "human_labels_corrected.csv")
df.to_csv(out, index=False, encoding="utf-8-sig")
print()
print("wrote", out)
