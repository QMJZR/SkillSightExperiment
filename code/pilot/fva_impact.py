"""How much FVA discoverability does the family prior cost?"""
import json
import os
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
skill_ids = [str(s["skill_id"]) for s in corpus]
sid2idx = {s: i for i, s in enumerate(skill_ids)}
TASKS = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]


def family(sid):
    for t in TASKS:
        if sid.startswith(t + "_"):
            return t
    return "web"


fam = np.array([family(s) for s in skill_ids])

key = pd.read_csv(os.path.join(LBL, "annotation_pilot_key.csv"))
key["pair_id"] = key["pair_id"].astype(str)
key["skill_id"] = key["skill_id"].astype(str)
key["query_id"] = key["query_id"].astype(str)
ds = pd.read_csv(os.path.join(LBL, "llm_labels_deepseek_pilot500_merged.csv"))
glm = pd.read_csv(os.path.join(LBL, "llm_labels_glm_pilot500_merged.csv"))
ds["pair_id"] = ds["pair_id"].astype(str)
glm["pair_id"] = glm["pair_id"].astype(str)

merged = pd.merge(
    ds[["pair_id", "functional_status"]], glm[["pair_id", "functional_status"]],
    on="pair_id", suffixes=("_ds", "_glm")
)
fva = merged[(merged["functional_status_ds"] == "valid") & (merged["functional_status_glm"] == "valid")]["pair_id"].tolist()
gold_pairs = set(key[key["is_gold"] == 1]["pair_id"])
fva = [p for p in fva if p not in gold_pairs]
print("FVA pairs:", len(fva))

pair2row = {r["pair_id"]: r for _, r in key.iterrows()}

d = np.load(os.path.join(LBL, "dense_top100_8k.npz"), allow_pickle=True)
qids = [str(q) for q in d["query_ids"]]
tasks = np.array([str(t) for t in d["tasks"]])
idx = d["indices"]
scores = d["scores"].astype(np.float32)

qid2row = {q: i for i, q in enumerate(qids)}
base_order = np.argsort(-scores, axis=1)[:, :100]
fam_pen = (fam[idx] != tasks[:, None]).astype(np.float32)
adj_order = np.argsort(-(scores - 0.5 * fam_pen), axis=1)[:, :100]


def rank_of(order, r, sid):
    pos = np.where(idx[r][order[r]] == sid2idx[sid])[0]
    return int(pos[0]) + 1 if len(pos) else 999


rows = []
for p in fva:
    row = pair2row.get(p)
    if row is None:
        continue
    qid, sid = row["query_id"], row["skill_id"]
    r = qid2row.get(qid)
    if r is None:
        continue
    b = rank_of(base_order, r, sid)
    a = rank_of(adj_order, r, sid)
    rows.append({"pair_id": p, "query_id": qid, "task": row["task"], "skill_id": sid,
                 "family": family(sid), "base_rank": b, "adj_rank": a})

df = pd.DataFrame(rows)
print()
print(df.to_string(index=False))
print()
for k in (5, 10, 20, 100):
    b = (df["base_rank"] <= k).mean()
    a = (df["adj_rank"] <= k).mean()
    print(f"FVA@{k:<3d} base {b:.1%}  adjusted {a:.1%}  delta {a-b:+.1%}")
print()
print("FVA family distribution:", df["family"].value_counts().to_dict())
df.to_csv(os.path.join(AUD, "fva_impact_family_prior.csv"), index=False, encoding="utf-8-sig")
