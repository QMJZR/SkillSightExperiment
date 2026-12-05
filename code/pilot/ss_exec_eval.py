"""Does the executability filter still help on top of SkillSight?"""
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd

BASE = r"C:\Users\22644\Desktop\NLP学习\实验推进"
AUD = os.path.join(BASE, "outputs", "audit_20261123")
SR = os.path.join(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight\复现实验\SkillSight复现",
    "third_party", "SR-Agents-main",
)
CORPUS_ZIP = os.path.join(SR, "data", "bench", "corpus", "corpus.json.zip")

with zipfile.ZipFile(CORPUS_ZIP) as z:
    with z.open("corpus.json") as fh:
        corpus = json.load(fh)
skill_ids = [str(s["skill_id"]) for s in corpus]

exec_score = np.zeros(len(corpus), dtype=np.float32)
for i, s in enumerate(corpus):
    text = str(s.get("content", ""))
    blocks = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", text, re.S)
    code = "\n".join(blocks)
    n_def = len(re.findall(r"\bdef\s+\w+\s*\(", text))
    n_import = len(re.findall(r"^\s*(?:import|from)\s+\w+", text, re.M))
    n_stmt = len(re.findall(r"^\s*(?:[a-zA-Z_][\w\.]*\s*=|return\b|if\b|for\b|with\b)", code, re.M))
    exec_score[i] = n_def + n_import + min(n_stmt, 20) / 5.0

d = np.load(os.path.join(AUD, "skillsight_top100.npz"), allow_pickle=True)
qids = [str(q) for q in d["query_ids"]]
tasks = np.array([str(t) for t in d["tasks"]])
idx = d["indices"]
scores = d["scores"].astype(np.float32)

INST_DIR = os.path.join(SR, "data", "bench", "instances")
gold = {}
for task in ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]:
    inst = json.loads(open(os.path.join(INST_DIR, f"{task}.json"), encoding="utf-8").read())
    for x in inst:
        gold[str(x["instance_id"])] = set(str(g) for g in x.get("skill_annotations", []))


def recall(order_pos, k, mask):
    vals = []
    for r in np.where(mask)[0]:
        gs = gold.get(qids[r], set())
        if not gs:
            continue
        top = idx[r][order_pos[r][:k]]
        vals.append(len(gs & {skill_ids[j] for j in top}) / len(gs))
    return sum(vals) / len(vals) if vals else float("nan")


base_order = np.argsort(-scores, axis=1)[:, :100]
print("=== SkillSight baseline R@10 by task ===")
for t in ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]:
    print(f"  {t:14s} {recall(base_order, 10, tasks == t):.4f}")
print(f"  {'all':14s} {recall(base_order, 10, np.ones(len(qids), bool)):.4f}")
print()

print("=== generic share in SkillSight top-k ===")
for k in (5, 10, 100):
    flat = idx[:, :k]
    print(f"  top-{k}: {(exec_score[flat] == 0).mean():.1%}")

print()
print("=== exec penalty on SkillSight ===")
for lam in (0.5, 1.0, 2.0, 4.0):
    adj = scores - lam * (exec_score[idx] == 0)
    order = np.argsort(-adj, axis=1)[:, :100]
    all_r = recall(order, 10, np.ones(len(qids), bool))
    bc = recall(order, 10, tasks == "bigcodebench")
    base_all = recall(base_order, 10, np.ones(len(qids), bool))
    base_bc = recall(base_order, 10, tasks == "bigcodebench")
    print(f"  lam={lam:<4} all {all_r:.4f} ({all_r-base_all:+.4f})  bc {bc:.4f} ({bc-base_bc:+.4f})")
