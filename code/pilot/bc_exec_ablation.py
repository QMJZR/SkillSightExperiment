"""Ablation + full-benchmark check for executability-aware rescoring.

Baselines to beat:
  - random penalty on the same fraction of top-100 candidates
  - length-only penalty
  - description-only / no-code heuristic already is exec_score
"""
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd

BASE = r"C:\Users\22644\Desktop\NLP学习\实验推进"
AUD = os.path.join(BASE, "outputs", "audit_20261123")
LBL = os.path.join(BASE, "标注")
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
length = np.zeros(len(corpus), dtype=np.float32)
has_code_fence = np.zeros(len(corpus), dtype=np.float32)
for i, s in enumerate(corpus):
    text = str(s.get("content", ""))
    blocks = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", text, re.S)
    code = "\n".join(blocks)
    n_def = len(re.findall(r"\bdef\s+\w+\s*\(", text))
    n_import = len(re.findall(r"^\s*(?:import|from)\s+\w+", text, re.M))
    n_stmt = len(re.findall(r"^\s*(?:[a-zA-Z_][\w\.]*\s*=|return\b|if\b|for\b|with\b)", code, re.M))
    exec_score[i] = n_def + n_import + min(n_stmt, 20) / 5.0
    length[i] = len(text)
    has_code_fence[i] = 1.0 if blocks else 0.0

d = np.load(os.path.join(LBL, "dense_top100_8k.npz"), allow_pickle=True)
qids = [str(q) for q in d["query_ids"]]
tasks = np.array([str(t) for t in d["tasks"]])
idx = d["indices"]
scores = d["scores"]

# gold per instance for all tasks
INST_DIR = os.path.join(SR, "data", "bench", "instances")
gold = {}
for task in ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]:
    inst = json.loads(open(os.path.join(INST_DIR, f"{task}.json"), encoding="utf-8").read())
    for x in inst:
        raw = x.get("skill_annotations", [])
        if isinstance(raw, str):
            ids = set(g.strip() for g in raw.strip("[]").replace("'", "").split(",") if g.strip())
        else:
            ids = set(str(g) for g in raw)
        gold[str(x["instance_id"])] = ids


def recall(order_pos, k, row_mask):
    vals = []
    for r in np.where(row_mask)[0]:
        gs = gold.get(qids[r], set())
        if not gs:
            continue
        top = idx[r][order_pos[r][:k]]
        cand = {skill_ids[j] for j in top}
        vals.append(len(gs & cand) / len(gs))
    return sum(vals) / len(vals) if vals else float("nan")


def run(penalty, lam, k=10):
    adj = scores - lam * penalty[idx]
    order = np.argsort(-adj, axis=1)[:, :100]
    return recall(order, k, np.ones(len(qids), bool)), order


base_order = np.argsort(-scores, axis=1)[:, :100]
base_all = recall(base_order, 10, np.ones(len(qids), bool))
base_bc = recall(base_order, 10, tasks == "bigcodebench")
print(f"Dense R@10: all {base_all:.4f}  bigcodebench {base_bc:.4f}")
print()

# per-task baseline
print("=== per-task baseline R@10 ===")
for t in ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]:
    m = tasks == t
    print(f"  {t:14s} {recall(base_order, 10, m):.4f}")
print()

rng = np.random.default_rng(0)
n_zero = int((exec_score == 0).sum())
print(f"exec_score==0: {n_zero}/{len(corpus)} = {n_zero/len(corpus):.1%}")
print()

print("=== main: exec penalty, lambda sweep ===")
for lam in (0.02, 0.05, 0.1, 0.2, 0.5):
    all_r, order = run(exec_score == 0, lam)
    bc = recall(order, 10, tasks == "bigcodebench")
    print(f"  lam={lam:<4} all {all_r:.4f} ({all_r-base_all:+.4f})  bc {bc:.4f} ({bc-base_bc:+.4f})")

print()
print("=== ablation: random penalty at same global rate ===")
rand_mask = np.zeros(len(corpus), dtype=np.float32)
rand_mask[rng.choice(len(corpus), n_zero, replace=False)] = 1.0
for lam in (0.05, 0.2):
    all_r, order = run(rand_mask, lam)
    bc = recall(order, 10, tasks == "bigcodebench")
    print(f"  lam={lam:<4} all {all_r:.4f} ({all_r-base_all:+.4f})  bc {bc:.4f} ({bc-base_bc:+.4f})")

print()
print("=== ablation: random penalty inside top-100 only ===")
# same fraction as observed generic share inside each row's top-100
share = (exec_score[idx] == 0).mean(axis=1, keepdims=True)
rand_top = (rng.random(idx.shape) < share).astype(np.float32)
for lam in (0.05, 0.2):
    adj = scores - lam * rand_top
    order = np.argsort(-adj, axis=1)[:, :100]
    all_r = recall(order, 10, np.ones(len(qids), bool))
    bc = recall(order, 10, tasks == "bigcodebench")
    print(f"  lam={lam:<4} all {all_r:.4f} ({all_r-base_all:+.4f})  bc {bc:.4f} ({bc-base_bc:+.4f})")

print()
print("=== ablation: length penalty (shorter = penalised) ===")
len_p = 1.0 - (length / length.max())
for lam in (0.05, 0.2):
    all_r, order = run(len_p, lam)
    bc = recall(order, 10, tasks == "bigcodebench")
    print(f"  lam={lam:<4} all {all_r:.4f} ({all_r-base_all:+.4f})  bc {bc:.4f} ({bc-base_bc:+.4f})")

print()
print("=== ablation: no-code-fence penalty ===")
for lam in (0.05, 0.2):
    all_r, order = run(has_code_fence == 0, lam)
    bc = recall(order, 10, tasks == "bigcodebench")
    print(f"  lam={lam:<4} all {all_r:.4f} ({all_r-base_all:+.4f})  bc {bc:.4f} ({bc-base_bc:+.4f})")
