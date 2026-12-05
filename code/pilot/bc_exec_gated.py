"""Gated version: apply executability penalty only to bigcodebench rows."""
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
for i, s in enumerate(corpus):
    text = str(s.get("content", ""))
    blocks = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", text, re.S)
    code = "\n".join(blocks)
    n_def = len(re.findall(r"\bdef\s+\w+\s*\(", text))
    n_import = len(re.findall(r"^\s*(?:import|from)\s+\w+", text, re.M))
    n_stmt = len(re.findall(r"^\s*(?:[a-zA-Z_][\w\.]*\s*=|return\b|if\b|for\b|with\b)", code, re.M))
    exec_score[i] = n_def + n_import + min(n_stmt, 20) / 5.0

d = np.load(os.path.join(LBL, "dense_top100_8k.npz"), allow_pickle=True)
qids = [str(q) for q in d["query_ids"]]
tasks = np.array([str(t) for t in d["tasks"]])
idx = d["indices"]
scores = d["scores"]
qid2row = {q: i for i, q in enumerate(qids)}

INST_DIR = os.path.join(SR, "data", "bench", "instances")
gold = {}
for task in ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]:
    inst = json.loads(open(os.path.join(INST_DIR, f"{task}.json"), encoding="utf-8").read())
    for x in inst:
        gold[str(x["instance_id"])] = set(str(g) for g in x.get("skill_annotations", []))

sample = pd.read_csv(os.path.join(LBL, "pilot_sample.csv"))
sample["query_id"] = sample["query_id"].astype(str)

LAM = 0.05
base_order = np.argsort(-scores, axis=1)[:, :100]
adj = scores - LAM * (exec_score[idx] == 0)
adj_order = np.argsort(-adj, axis=1)[:, :100]
bc_mask = tasks == "bigcodebench"


def recall(order_pos, k, rows):
    vals = []
    for r in rows:
        gs = gold.get(qids[r], set())
        if not gs:
            continue
        top = idx[r][order_pos[r][:k]]
        vals.append(len(gs & {skill_ids[j] for j in top}) / len(gs))
    return sum(vals) / len(vals) if vals else float("nan")


out = []
for split in ("pilot", "validation"):
    ids = [q for q in sample[sample["split"] == split]["query_id"] if q in qid2row]
    rows = [qid2row[q] for q in ids]
    for k in (5, 10):
        for name, order in (("base", base_order), ("global", adj_order)):
            vals = [recall(order, k, [r]) for r in rows]
            out.append({"split": split, "k": k, "mode": name, "n": len(rows), "recall": sum(vals) / len(vals)})
        # gated: base everywhere, adj only on bigcodebench
        vals = []
        for r in rows:
            order = adj_order if bc_mask[r] else base_order
            gs = gold.get(qids[r], set())
            if not gs:
                continue
            top = idx[r][order[r][:k]]
            vals.append(len(gs & {skill_ids[j] for j in top}) / len(gs))
        out.append({"split": split, "k": k, "mode": "gated", "n": len(rows), "recall": sum(vals) / len(vals)})

df = pd.DataFrame(out)
piv = df.pivot_table(index=["split", "k"], columns="mode", values="recall")
piv["d_gated"] = piv["gated"] - piv["base"]
piv["d_global"] = piv["global"] - piv["base"]
print(piv.round(4).to_string())
piv.reset_index().to_csv(os.path.join(AUD, "bc_exec_gated_holdout.csv"), index=False, encoding="utf-8-sig")
