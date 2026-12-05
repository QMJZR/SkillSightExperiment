"""Upper-bound diagnostic: penalise candidates outside the query's task family.

All SRA-Bench golds are same-family, so this measures how much of the retrieval
failure is cross-family contamination. It uses the skill_id prefix, which is
dataset metadata, so treat this as an upper bound, not a deployable method.
"""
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
TASKS = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]


def family(sid):
    for t in TASKS:
        if sid.startswith(t + "_"):
            return t
    return "web"


fam = np.array([family(s) for s in skill_ids])
INST_DIR = os.path.join(SR, "data", "bench", "instances")
gold = {}
for task in TASKS:
    inst = json.loads(open(os.path.join(INST_DIR, f"{task}.json"), encoding="utf-8").read())
    for x in inst:
        gold[str(x["instance_id"])] = set(str(g) for g in x.get("skill_annotations", []))


def load(path):
    d = np.load(path, allow_pickle=True)
    return ([str(q) for q in d["query_ids"]],
            np.array([str(t) for t in d["tasks"]]),
            d["indices"], d["scores"].astype(np.float32))


def recall(order, k, rows, idx, qids, skill_ids, gold):
    vals = []
    for r in rows:
        gs = gold.get(qids[r], set())
        if not gs:
            continue
        top = idx[r][order[r][:k]]
        vals.append(len(gs & {skill_ids[j] for j in top}) / len(gs))
    return float(np.mean(vals)) if vals else float("nan")


for name, path in [
    ("Dense 8k", os.path.join(LBL, "dense_top100_8k.npz")),
    ("SkillSight", os.path.join(AUD, "skillsight_top100.npz")),
]:
    qids, tasks, idx, scores = load(path)
    print("=" * 70)
    print(name)
    base_order = np.argsort(-scores, axis=1)[:, :100]
    b_all = recall(base_order, 10, np.arange(len(qids)), idx, qids, skill_ids, gold)
    print(f"  baseline R@10 all {b_all:.4f}")

    for lam in (0.2, 0.5, 1.0, 2.0):
        # per-row family: skill must match the query task
        qfam = tasks[:, None]
        penalty = (fam[idx] != qfam).astype(np.float32)
        adj = scores - lam * penalty
        order = np.argsort(-adj, axis=1)[:, :100]
        a_all = recall(order, 10, np.arange(len(qids)), idx, qids, skill_ids, gold)
        parts = []
        for t in TASKS:
            rows = np.where(tasks == t)[0]
            b = recall(base_order, 10, rows, idx, qids, skill_ids, gold)
            a = recall(order, 10, rows, idx, qids, skill_ids, gold)
            parts.append(f"{t[:6]}:{b:.3f}->{a:.3f}")
        print(f"  lam={lam:<4} all {a_all:.4f} ({a_all-b_all:+.4f})  {' '.join(parts)}")
    print()
