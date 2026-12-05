"""Can a text classifier recover the task family without the skill_id prefix?

If yes, the family prior becomes a deployable signal instead of metadata leakage.
"""
import json
import os
import zipfile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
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


labels = np.array([family(s) for s in skill_ids])
texts = []
for s in corpus:
    t = " ".join(str(s.get(k, "")) for k in ("name", "description"))
    c = str(s.get("content", ""))[:3000]
    texts.append(t + " " + c)

print("docs", len(texts))
print("label counts", dict(zip(*np.unique(labels, return_counts=True))))

idx_tr, idx_te = train_test_split(
    np.arange(len(texts)), test_size=0.2, random_state=0, stratify=labels
)
print("train", len(idx_tr), "test", len(idx_te))

vec = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xtr = vec.fit_transform([texts[i] for i in idx_tr])
Xte = vec.transform([texts[i] for i in idx_te])
print("features", Xtr.shape[1])

clf = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)
clf.fit(Xtr, labels[idx_tr])
pred = clf.predict(Xte)

print()
print("=== classification report (test) ===")
print(classification_report(labels[idx_te], pred, digits=3, zero_division=0))

print("=== confusion matrix (rows=true, cols=pred) ===")
classes = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench", "web"]
cm = confusion_matrix(labels[idx_te], pred, labels=classes)
print("true\\pred " + " ".join(f"{c[:6]:>7s}" for c in classes))
for c, row in zip(classes, cm):
    print(f"{c[:10]:10s} " + " ".join(f"{v:7d}" for v in row))

# how often is a non-web skill predicted as web?
nonweb = labels[idx_te] != "web"
p = pred[nonweb]
print()
print(f"non-web test items: {nonweb.sum()}")
print(f"  predicted as web: {(p == 'web').sum()} ({(p=='web').mean():.1%})")
print(f"  predicted same family: {(p == labels[idx_te][nonweb]).mean():.1%}")

np.save(os.path.join(AUD, "_family_test_idx.npy"), idx_te)
np.save(os.path.join(AUD, "_family_test_pred.npy"), pred)
