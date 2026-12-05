"""Family prior using predicted families instead of skill_id prefixes."""
import json
import os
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

# predict for the whole corpus (training rows are optimistic; test rows are not)
Xall = vec.transform(texts)
pred_fam = clf.predict(Xall)
print("predicted family counts:", dict(zip(*np.unique(pred_fam, return_counts=True))))
print("true family counts    :", dict(zip(*np.unique(true_fam, return_counts=True))))
print("overall agreement", (pred_fam == true_fam).mean())

INST_DIR = os.path.join(SR, "data", "bench", "instances")
gold = {}
for task in TASKS:
    inst = json.loads(open(os.path.join(INST_DIR, f"{task}.json"), encoding="utf-8").read())
    for x in inst:
        gold[str(x["instance_id"])] = set(str(g) for g in x.get("skill_annotations", []))


def load(path):
    d = np.load(path, allow_pickle=True)
    return ([str(q) for q in d["query_ids"]], np.array([str(t) for t in d["tasks"]]),
            d["indices"], d["scores"].astype(np.float32))


def recall(order, k, rows, idx, qids):
    vals = []
    for r in rows:
        gs = gold.get(qids[r], set())
        if not gs:
            continue
        top = idx[r][order[r][:k]]
        vals.append(len(gs & {skill_ids[j] for j in top}) / len(gs))
    return float(np.mean(vals)) if vals else float("nan")


for name, path in [
    ("Dense", os.path.join(LBL, "dense_top100_8k.npz")),
    ("SkillSight", os.path.join(AUD, "skillsight_top100.npz")),
]:
    qids, tasks, idx, scores = load(path)
    print()
    print("=" * 70)
    print(name)
    base_order = np.argsort(-scores, axis=1)[:, :100]
    b_all = recall(base_order, 10, np.arange(len(qids)), idx, qids)
    print(f"  baseline R@10 {b_all:.4f}")

    for label, fam_arr in (("true_id", true_fam), ("predicted", pred_fam)):
        penalty = (fam_arr[idx] != tasks[:, None]).astype(np.float32)
        adj = scores - 0.5 * penalty
        order = np.argsort(-adj, axis=1)[:, :100]
        a_all = recall(order, 10, np.arange(len(qids)), idx, qids)
        parts = []
        for t in TASKS:
            rows = np.where(tasks == t)[0]
            parts.append(f"{t[:6]}:{recall(order,10,rows,idx,qids):.3f}")
        print(f"  {label:10s} all {a_all:.4f} ({a_all-b_all:+.4f})  {' '.join(parts)}")
