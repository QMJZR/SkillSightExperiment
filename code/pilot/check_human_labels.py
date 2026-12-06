import os

import pandas as pd

L = r"C:\Users\22644\Desktop\NLP学习\实验推进\标注"
P = r"C:\Users\22644\Desktop\skillret_标注_144\skillret_标注_144\标注表_144_已标注.xlsx"

lab = pd.read_excel(P, sheet_name="标注表")
cand = pd.read_csv(os.path.join(L, "validation_fm_candidates.csv"))

lab["pair_id"] = lab["pair_id"].astype(str).str.strip()
cand["pair_id"] = cand["pair_id"].astype(str).str.strip()
print("labeled", len(lab), "candidates", len(cand))
print("pair_id overlap", len(set(lab["pair_id"]) & set(cand["pair_id"])))
print("missing from labeled", len(set(cand["pair_id"]) - set(lab["pair_id"])))
print("extra in labeled", len(set(lab["pair_id"]) - set(cand["pair_id"])))
print()

print("=== fill rates ===")
for c in ["human_status", "human_sem", "missing_type", "fm", "notes"]:
    s = lab[c]
    nonnull = s.notna().sum()
    nonempty = s.astype(str).str.strip().replace({"nan": ""}).ne("").sum()
    print(f"  {c:14s} nonnull={nonnull:3d} nonempty={nonempty:3d}")
print()

print("=== value counts ===")
for c in ["human_status", "human_sem", "missing_type", "fm"]:
    print(c, lab[c].astype(str).str.strip().replace({"nan": ""}).value_counts().to_dict())
print()

# normalize
lab["h_status"] = lab["human_status"].astype(str).str.strip().str.lower()
lab["h_sem"] = pd.to_numeric(lab["human_sem"], errors="coerce")
lab["h_miss"] = lab["missing_type"].astype(str).str.strip().str.lower().replace({"nan": "", "none": ""})
lab["h_fm"] = lab["fm"].astype(str).str.strip().str.lower()

def rules(row):
    st, sem, miss, fm = row["h_status"], row["h_sem"], row["h_miss"], row["h_fm"]
    issues = []
    if st not in {"valid", "invalid"}:
        issues.append("bad_status")
    if pd.isna(sem) or sem not in (0, 1, 2):
        issues.append("bad_sem")
    if st == "valid" and miss:
        issues.append("valid_with_missing")
    if st == "invalid" and not miss:
        issues.append("invalid_no_missing")
    if miss not in {"", "core", "glue"}:
        issues.append("bad_missing")
    expected = "yes" if (sem == 2 and st == "invalid" and miss == "core") else "no"
    if fm not in {"yes", "no"}:
        issues.append("bad_fm")
    elif fm != expected:
        issues.append(f"fm_should_be_{expected}")
    return issues

lab["issues"] = lab.apply(rules, axis=1)
bad = lab[lab["issues"].str.len() > 0]
print(f"=== rule violations: {len(bad)} ===")
for _, r in bad.iterrows():
    print(f"  {r['pair_id']}  st={r['h_status']} sem={r['h_sem']} miss={r['h_miss']} fm={r['h_fm']}  -> {r['issues']}")
