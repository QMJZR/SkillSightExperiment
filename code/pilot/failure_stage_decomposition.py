"""Failure stage decomposition on the full benchmark and the pilot sample.

Layers:
  0. Dense baseline
  1. + task-family prior (true prefix; predicted family is ~0.3pp lower)
  2. + executability filter, gated to bigcodebench
  3. + near-tie constraint rescoring is evaluated separately on E4 (n=17)
"""
import json
import os
import re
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
qid2row = {q: i for i, q in enumerate(qids)}

sample = pd.read_csv(os.path.join(LBL, "pilot_sample.csv"))
sample["query_id"] = sample["query_id"].astype(str)
pilot_rows = [qid2row[q] for q in sample[sample["split"] == "pilot"]["query_id"] if q in qid2row]

M = idx.shape[1]
fam_pen = (fam[idx] != tasks[:, None]).astype(np.float32)
exec_pen = (ex[idx] == 0).astype(np.float32)

orders = {}
orders["0_baseline"] = np.argsort(-scores, axis=1)[:, :M]
orders["1_family"] = np.argsort(-(scores - 0.5 * fam_pen), axis=1)[:, :M]
# exec only on bigcodebench, applied after family prior
s2 = scores - 0.5 * fam_pen
bc = tasks == "bigcodebench"
s2[bc] = s2[bc] - 0.05 * exec_pen[bc]
orders["2_family_exec"] = np.argsort(-s2, axis=1)[:, :M]


def metrics(order, k, rows):
    recalls, hits = [], []
    for r in rows:
        gs = gold.get(qids[r], set())
        if not gs:
            continue
        top = idx[r][order[r][:k]]
        cand = {skill_ids[j] for j in top}
        recalls.append(len(gs & cand) / len(gs))
        hits.append(1.0 if (gs & cand) else 0.0)
    return float(np.mean(recalls)), float(np.mean(hits))


print("=== full benchmark (5,400) ===")
print(f"{'layer':16s} {'R@10':>8s} {'H@10':>8s} {'fail@10':>9s}")
rows_all = np.arange(len(qids))
for name, order in orders.items():
    r, h = metrics(order, 10, rows_all)
    print(f"{name:16s} {r:8.4f} {h:8.4f} {1-h:9.1%}")

print()
print("=== pilot sample (100) ===")
print(f"{'layer':16s} {'R@10':>8s} {'H@10':>8s} {'fail@10':>9s}")
for name, order in orders.items():
    r, h = metrics(order, 10, pilot_rows)
    print(f"{name:16s} {r:8.4f} {h:8.4f} {1-h:9.1%}")

print()
print("=== bigcodebench (1,140) ===")
rows_bc = np.where(bc)[0]
print(f"{'layer':16s} {'R@10':>8s} {'H@10':>8s} {'fail@10':>9s}")
for name, order in orders.items():
    r, h = metrics(order, 10, rows_bc)
    print(f"{name:16s} {r:8.4f} {h:8.4f} {1-h:9.1%}")

print()
print("=== generic share inside bigcodebench top-5, by layer ===")
for name, order in orders.items():
    top5 = idx[rows_bc][:, :5]
    print(f"  {name:16s} {((ex[top5] == 0).mean()):.1%}")

# save
out = []
for scope, rows in (("all", rows_all), ("pilot", pilot_rows), ("bigcodebench", rows_bc)):
    for name, order in orders.items():
        r, h = metrics(order, 10, rows)
        out.append({"scope": scope, "layer": name, "R10": r, "H10": h, "fail10": 1 - h, "n": len(rows)})
pd.DataFrame(out).to_csv(os.path.join(AUD, "failure_stage_decomposition.csv"), index=False, encoding="utf-8-sig")
