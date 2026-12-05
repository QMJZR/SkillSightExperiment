"""Ablations for the predicted-family prior."""
import json
import os
import re
import zipfile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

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
TASKS = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]


def family(sid):
    for t in TASKS:
        if sid.startswith(t + "_"):
            return t
    return "web"


true_fam = np.array([family(s) for s in skill_ids])
texts = []
for s in corpus:
    t = " ".join(str(s.get(k, "")) for k in ("name", "description"))
    texts.append(t + " " + str(s.get("content", ""))[:3000])

idx_tr, _ = train_test_split(np.arange(len(texts)), test_size=0.2, random_state=0, stratify=true_fam)
vec = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xtr = vec.fit_transform([texts[i] for i in idx_tr])
clf = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)
clf.fit(Xtr, true_fam[idx_tr])
pred_fam = clf.predict(vec.transform(texts))

# executability score
ex = np.zeros(len(corpus), dtype=np.float32)
for i, s in enumerate(corpus):
    t = str(s.get("content", ""))
    b = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", t, re.S)
    c = "\n".join(b)
    ex[i] = (len(re.findall(r"\bdef\s+\w+\s*\(", t))
             + len(re.findall(r"^\s*(?:import|from)\s+\w+", t, re.M))
             + min(len(re.findall(r"^\s*(?:[a-zA-Z_][\w\.]*\s*=|return\b|if\b|for\b|with\b)", c, re.M)), 20) / 5.0)

INST_DIR = os.path.join(SR, "data", "bench", "instances")
gold = {}
for task in TASKS:
    inst = json.loads(open(os.path.join(INST_DIR, f"{task}.json"), encoding="utf-8").read())
    for x in inst:
        gold[str(x["instance_id"])] = set(str(g) for g in x.get("skill_annotations", []))

d = np.load(os.path.join(LBL, "dense_top100_8k.npz"), allow_pickle=True)
qids = [str(q) for q in d["query_ids"]]
tasks = np.array([str(t) for t in d["tasks"]])
idx = d["indices"]
scores = d["scores"].astype(np.float32)


def recall(order, k, rows):
    vals = []
    for r in rows:
        gs = gold.get(qids[r], set())
        if not gs:
            continue
        top = idx[r][order[r][:k]]
        vals.append(len(gs & {skill_ids[j] for j in top}) / len(gs))
    return float(np.mean(vals)) if vals else float("nan")


rows_all = np.arange(len(qids))
base = np.argsort(-scores, axis=1)[:, :100]
b_all = recall(base, 10, rows_all)
b_bc = recall(base, 10, np.where(tasks == "bigcodebench")[0])
print(f"baseline: all {b_all:.4f}  bigcodebench {b_bc:.4f}")
print()

rng = np.random.default_rng(0)


def run(penalty, lam, label):
    adj = scores - lam * penalty
    order = np.argsort(-adj, axis=1)[:, :100]
    a_all = recall(order, 10, rows_all)
    a_bc = recall(order, 10, np.where(tasks == "bigcodebench")[0])
    print(f"{label:34s} all {a_all:.4f} ({a_all-b_all:+.4f})  bc {a_bc:.4f} ({a_bc-b_bc:+.4f})")


fam_pen = (pred_fam[idx] != tasks[:, None]).astype(np.float32)
run(fam_pen, 0.5, "predicted family prior")

# random family labels
rand_fam = rng.permutation(pred_fam)
run((rand_fam[idx] != tasks[:, None]).astype(np.float32), 0.5, "random family labels")

# only penalise web candidates
web_pen = (pred_fam[idx] == "web").astype(np.float32)
run(web_pen, 0.5, "penalise predicted-web only")

# only penalise non-bigcodebench on bigcodebench rows
bc_only = np.zeros_like(fam_pen)
m = tasks == "bigcodebench"
bc_only[m] = fam_pen[m]
run(bc_only, 0.5, "family prior only on bigcodebench")

# family prior + executability
combo = np.clip(fam_pen + (ex[idx] == 0).astype(np.float32), 0, 2)
run(combo, 0.5, "family prior + exec filter")

# family prior at different lambda
for lam in (0.1, 0.2, 0.5, 1.0):
    run(fam_pen, lam, f"family prior lam={lam}")
