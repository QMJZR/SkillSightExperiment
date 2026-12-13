import math

import pandas as pd

from pathlib import Path
P = str(Path(__file__).resolve().parents[2] / "标注" / "validation_uncandidate_105_labeled.xlsx")
lab = pd.read_excel(P)
lab["h_fm"] = lab["fm"].astype(str).str.strip().str.lower()
lab["h_sem"] = pd.to_numeric(lab["human_sem"], errors="coerce")
lab["h_status"] = lab["human_status"].astype(str).str.strip().str.lower()
lab["rank_dense"] = lab["rank_dense"].astype(int)

# sampled queries
q_fm = set(lab[lab["h_fm"] == "yes"]["query_id"])
q_fm_r1 = set(lab[(lab["h_fm"] == "yes") & (lab["rank_dense"] == 1)]["query_id"])
q_fm_r2 = set(lab[(lab["h_fm"] == "yes") & (lab["rank_dense"] <= 2)]["query_id"])
n_q = lab["query_id"].nunique()
print("sampled queries", n_q)
print("queries with FM", len(q_fm), f"({len(q_fm)/n_q:.1%})")
print("queries with FM@rank1", len(q_fm_r1), f"({len(q_fm_r1)/n_q:.1%})")
print("queries with FM@rank<=2", len(q_fm_r2), f"({len(q_fm_r2)/n_q:.1%})")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# candidate set: corrected labels
corr = pd.read_csv(r"C:\Users\22644\Desktop\NLP学习\实验推进\outputs\audit_20261123\human_labels_corrected.csv")
corr["h_fm"] = corr["fm"].astype(str).str.strip().str.lower()
fail = corr[corr["stratum"] == "fail"]
print()
print("candidate-set fail FM pairs:", int((fail["h_fm"] == "yes").sum()),
      "queries:", fail[fail["h_fm"] == "yes"]["query_id"].nunique())

# combine
n_fail = 144
n_with_cand = 59
n_without = n_fail - n_with_cand
print(f"\nfail queries {n_fail}, with candidate {n_with_cand}, without {n_without}")

# candidate-set confirmed FM queries
cand_fm_q = set(fail[fail["h_fm"] == "yes"]["query_id"])
cand_fm_r1 = set(fail[(fail["h_fm"] == "yes") & (fail["rank_dense"] == 1)]["query_id"])
print("candidate-set FM queries:", len(cand_fm_q), " FM@rank1:", len(cand_fm_r1))

rate_fm = len(q_fm) / n_q
rate_r1 = len(q_fm_r1) / n_q

est_fm = len(cand_fm_q) + n_without * rate_fm
est_r1 = len(cand_fm_r1) + n_without * rate_r1
print()
for name, est in [("FM present", est_fm), ("FM@rank1", est_r1)]:
    p = est / n_fail
    lo, hi = wilson(int(round(est)), n_fail)
    print(f"{name:12s} est={est:.1f}/{n_fail} = {p:.1%}  approx CI [{lo:.1%}, {hi:.1%}]")
