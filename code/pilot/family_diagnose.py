"""Diagnose task-family alignment: are golds and top-100 candidates same-family?"""
import json
import os
import zipfile
from collections import Counter

import numpy as np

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


def family(sid: str) -> str:
    for t in TASKS:
        if sid.startswith(t + "_"):
            return t
    return "web"


fam = np.array([family(s) for s in skill_ids])
print("corpus family distribution:")
for f, c in Counter(fam.tolist()).most_common():
    print(f"  {f:14s} {c:6d}")

INST_DIR = os.path.join(SR, "data", "bench", "instances")
gold = {}
for task in TASKS:
    inst = json.loads(open(os.path.join(INST_DIR, f"{task}.json"), encoding="utf-8").read())
    for x in inst:
        gold[str(x["instance_id"])] = set(str(g) for g in x.get("skill_annotations", []))

D = np.load(os.path.join(LBL, "dense_top100_8k.npz"), allow_pickle=True)
qids = [str(q) for q in D["query_ids"]]
tasks = np.array([str(t) for t in D["tasks"]])
idx = D["indices"]

print()
print("=== gold family composition (per task) ===")
for t in TASKS:
    gs = [g for q, s in gold.items() if q.startswith(t + "_") for g in s]
    c = Counter(family(g) for g in gs)
    tot = sum(c.values())
    same = c.get(t, 0)
    print(f"  {t:14s} golds={tot:5d} same_family={same:5d} ({same/tot:.1%})  {dict(c)}")

print()
print("=== top-k same-family share (Dense) ===")
for t in TASKS:
    rows = np.where(tasks == t)[0]
    for k in (5, 10, 100):
        share = (fam[idx[rows][:, :k]] == t).mean()
        print(f"  {t:14s} top-{k:<3d} {share:.1%}")
    print()

print("=== cross-family candidates that are web_ ===")
for t in TASKS:
    rows = np.where(tasks == t)[0]
    share = (fam[idx[rows][:, :5]] == "web").mean()
    print(f"  {t:14s} web share in top-5: {share:.1%}")
