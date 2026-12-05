"""Evaluate executability-aware rescoring on all 1,140 bigcodebench queries.

Uses the Dense top-100 export. Penalises skills with no executable code
(exec_score == 0) and measures recall@k change.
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
sid2idx = {s: i for i, s in enumerate(skill_ids)}

# executable score per corpus position
exec_score = np.zeros(len(corpus), dtype=np.float32)
code_ratio = np.zeros(len(corpus), dtype=np.float32)
for i, s in enumerate(corpus):
    text = str(s.get("content", ""))
    blocks = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", text, re.S)
    code = "\n".join(blocks)
    n_def = len(re.findall(r"\bdef\s+\w+\s*\(", text))
    n_import = len(re.findall(r"^\s*(?:import|from)\s+\w+", text, re.M))
    n_stmt = len(re.findall(r"^\s*(?:[a-zA-Z_][\w\.]*\s*=|return\b|if\b|for\b|with\b)", code, re.M))
    exec_score[i] = n_def + n_import + min(n_stmt, 20) / 5.0
    code_ratio[i] = len(code) / max(len(text), 1)

print("corpus", len(corpus))
print("exec_score==0:", int((exec_score == 0).sum()), f"({(exec_score==0).mean():.1%})")

# gold from instances
inst = json.loads(open(os.path.join(SR, "data", "bench", "instances", "bigcodebench.json"), encoding="utf-8").read())
gold = {}
for x in inst:
    gold[str(x["instance_id"])] = set(str(g) for g in x["skill_annotations"])
    if isinstance(x["skill_annotations"], str):
        gold[str(x["instance_id"])] = set(g.strip() for g in x["skill_annotations"].strip("[]").replace("'", "").split(",") if g.strip())
print("instances", len(gold))
print("sample gold", list(gold.items())[:1])

d = np.load(os.path.join(LBL, "dense_top100.npz"), allow_pickle=True)
qids = [str(q) for q in d["query_ids"]]
tasks = [str(t) for t in d["tasks"]]
idx = d["indices"]
scores = d["scores"]
rows = [i for i, t in enumerate(tasks) if t == "bigcodebench"]
print("bigcodebench rows", len(rows))

# sanity: gold coverage in instances
n_gold = sum(len(gold.get(qids[i], set())) for i in rows)
print("total gold mentions", n_gold)


def eval_recall(order_pos, k):
    num, den = 0.0, 0
    for r in rows:
        qid = qids[r]
        gs = gold.get(qid, set())
        if not gs:
            continue
        pos = order_pos[r][:k]
        top = idx[r][pos]          # map positions back to corpus indices
        cand = {skill_ids[j] for j in top}
        num += len(gs & cand)
        den += len(gs)
    return num / den


def rescore(lam):
    adj = scores.copy()
    mask = exec_score[idx] == 0
    adj = adj - lam * mask
    order = np.argsort(-adj, axis=1)[:, :100]
    return order, adj


order0 = np.argsort(-scores, axis=1)[:, :100]
print()
print("=== Dense top-100: composition ===")
for k in (5, 10, 100):
    flat = idx[rows][:, :k]
    zero = (exec_score[flat] == 0).mean()
    print(f"  top-{k}: generic(exec=0) share = {zero:.1%}")

print()
print("=== recall ===")
base = {k: eval_recall(order0, k) for k in (1, 5, 10)}
print(f"Dense     R@1 {base[1]:.4f}  R@5 {base[5]:.4f}  R@10 {base[10]:.4f}")

results = []
for lam in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
    order, adj = rescore(lam)
    r = {k: eval_recall(order, k) for k in (1, 5, 10)}
    changed = int((order[:, 0] != order0[:, 0]).sum()) if False else int((np.argmax(adj, axis=1) != np.argmax(scores, axis=1)).sum())
    results.append({"lambda": lam, "R@1": r[1], "R@5": r[5], "R@10": r[10],
                    "dR@10": r[10] - base[10], "top1_changed": changed})
    print(f"lam={lam:<5} R@1 {r[1]:.4f}  R@5 {r[5]:.4f}  R@10 {r[10]:.4f}  "
          f"(dR@10 {r[10]-base[10]:+.4f}, top1 changed {changed})")

pd.DataFrame(results).to_csv(os.path.join(AUD, "bc_exec_filter_lambda.csv"), index=False, encoding="utf-8-sig")
