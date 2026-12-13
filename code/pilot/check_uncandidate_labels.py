import os

import pandas as pd

L = r"C:\Users\22644\Desktop\NLP学习\实验推进\标注"
from pathlib import Path
P = str(Path(__file__).resolve().parents[2] / "标注" / "validation_uncandidate_105_labeled.xlsx")

lab = pd.read_excel(P)
lab["pair_id"] = lab["pair_id"].astype(str).str.strip()
lab["h_status"] = lab["human_status"].astype(str).str.strip().str.lower()
lab["h_sem"] = pd.to_numeric(lab["human_sem"], errors="coerce")
lab["h_miss"] = lab["missing_type"].astype(str).str.strip().str.lower().replace({"nan": ""})
lab["h_fm"] = lab["fm"].astype(str).str.strip().str.lower()

sample = pd.read_csv(os.path.join(L, "validation_uncandidate_sample.csv"))
sample["pair_id"] = sample["pair_id"].astype(str).str.strip()

print("labeled", len(lab), "expected", len(sample))
print("overlap", len(set(lab["pair_id"]) & set(sample["pair_id"])))
print("missing", len(set(sample["pair_id"]) - set(lab["pair_id"])))
print("extra", len(set(lab["pair_id"]) - set(sample["pair_id"])))
print()

print("=== fill rates ===")
for c in ["human_status", "human_sem", "missing_type", "fm", "notes"]:
    s = lab[c].astype(str).str.strip().replace({"nan": ""})
    print(f"  {c:14s} nonempty={s.ne('').sum():3d}")
print()
print("status:", lab["h_status"].value_counts().to_dict())
print("sem:", lab["h_sem"].value_counts(dropna=False).to_dict())
print("missing:", lab["h_miss"].value_counts().to_dict())
print("fm:", lab["h_fm"].value_counts().to_dict())
print()

def issues(r):
    out = []
    st, sem, miss, fm = r["h_status"], r["h_sem"], r["h_miss"], r["h_fm"]
    if st not in {"valid", "invalid"}:
        out.append("bad_status")
    if pd.isna(sem) or sem not in (0, 1, 2):
        out.append("bad_sem")
    if st == "valid" and miss:
        out.append("valid_with_missing")
    if st == "invalid" and not miss:
        out.append("invalid_no_missing")
    if miss not in {"", "core", "glue"}:
        out.append("bad_missing")
    exp = "yes" if (sem == 2 and st == "invalid" and miss == "core") else "no"
    if fm not in {"yes", "no"}:
        out.append("bad_fm")
    elif fm != exp:
        out.append(f"fm_should_be_{exp}")
    return out

lab["issues"] = lab.apply(issues, axis=1)
bad = lab[lab["issues"].str.len() > 0]
print(f"=== rule violations: {len(bad)} ===")
for _, r in bad.iterrows():
    print(f"  {r['pair_id']} st={r['h_status']} sem={r['h_sem']} miss={r['h_miss']} fm={r['h_fm']} -> {r['issues']}")

print()
print("=== per-query pattern (suspicious uniformity) ===")
g = lab.groupby("query_id").agg(
    n=("pair_id", "size"),
    n_fm=("h_fm", lambda s: (s == "yes").sum()),
    n_sem2=("h_sem", lambda s: (s == 2).sum()),
    statuses=("h_status", lambda s: ",".join(sorted(set(s)))),
)
print(g.to_string())
