#!/usr/bin/env python
"""Executability-aware rescoring for code-retrieval tasks.

The signal is structural: skills whose body contains no callable code
(no `def`, no `import`, no assignment/return/control-flow statements inside
fences) are penalised when the query task is a code-generation task.

Usage
-----
    python code/pilot/exec_filter.py \
        --repo-root /path/to/SR-Agents-main \
        --topk-npz results/pilot/dense_top100.npz \
        --tasks bigcodebench \
        --lam 0.05 \
        --out results/exec_filter_dense_bc.json

The top-k npz must contain: indices, scores, query_ids, tasks.
Indices are positions into corpus.json order.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

TASKS = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]


def executability_scores(corpus: Sequence[dict]) -> np.ndarray:
    """Return one structural executability score per corpus entry.

    score = n_def + n_import + min(n_stmt, 20) / 5
    """
    scores = np.zeros(len(corpus), dtype=np.float32)
    for i, skill in enumerate(corpus):
        text = str(skill.get("content", ""))
        blocks = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", text, re.S)
        code = "\n".join(blocks)
        n_def = len(re.findall(r"\bdef\s+\w+\s*\(", text))
        n_import = len(re.findall(r"^\s*(?:import|from)\s+\w+", text, re.M))
        n_stmt = len(
            re.findall(
                r"^\s*(?:[a-zA-Z_][\w\.]*\s*=|return\b|if\b|for\b|with\b)",
                code,
                re.M,
            )
        )
        scores[i] = n_def + n_import + min(n_stmt, 20) / 5.0
    return scores


def load_gold(instances_dir: Path, tasks: Iterable[str]) -> dict[str, set[str]]:
    gold: dict[str, set[str]] = {}
    for task in tasks:
        path = instances_dir / f"{task}.json"
        if not path.exists():
            continue
        for item in json.loads(path.read_text(encoding="utf-8")):
            raw = item.get("skill_annotations", [])
            gold[str(item["instance_id"])] = {str(x) for x in raw}
    return gold


def macro_recall(
    order: np.ndarray,
    top_k: int,
    rows: np.ndarray,
    idx: np.ndarray,
    skill_ids: Sequence[str],
    query_ids: Sequence[str],
    gold: dict[str, set[str]],
) -> float:
    values = []
    for r in rows:
        gs = gold.get(query_ids[r], set())
        if not gs:
            continue
        top = idx[r][order[r][:top_k]]
        retrieved = {skill_ids[j] for j in top}
        values.append(len(gs & retrieved) / len(gs))
    return float(np.mean(values)) if values else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True, help="SR-Agents-main root")
    ap.add_argument("--topk-npz", required=True, help="npz with indices/scores/query_ids/tasks")
    ap.add_argument("--tasks", default="bigcodebench", help="comma-separated task names, or 'all'")
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--top-k", type=int, default=10, help="metric cutoff")
    ap.add_argument("--out", default=None, help="write JSON report here")
    args = ap.parse_args()

    repo_root = Path(args.repo_root)
    corpus = json.loads((repo_root / "data" / "bench" / "corpus" / "corpus.json").read_text(encoding="utf-8"))
    skill_ids = [str(s["skill_id"]) for s in corpus]
    exec_score = executability_scores(corpus)

    data = np.load(args.topk_npz, allow_pickle=True)
    idx = data["indices"]
    scores = data["scores"].astype(np.float32)
    query_ids = [str(q) for q in data["query_ids"]]
    tasks = np.array([str(t) for t in data["tasks"]])

    gold = load_gold(repo_root / "data" / "bench" / "instances", TASKS)

    if args.tasks.strip().lower() == "all":
        target = np.ones(len(tasks), dtype=bool)
    else:
        wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
        target = np.isin(tasks, list(wanted))

    rows = np.where(target)[0]
    if len(rows) == 0:
        raise SystemExit(f"no rows matched tasks={args.tasks}")

    base_order = np.argsort(-scores, axis=1)[:, : idx.shape[1]]
    adj_scores = scores - args.lam * (exec_score[idx] == 0)
    adj_order = np.argsort(-adj_scores, axis=1)[:, : idx.shape[1]]

    report: dict[str, object] = {
        "config": {
            "repo_root": str(repo_root),
            "topk_npz": str(args.topk_npz),
            "tasks": args.tasks,
            "lam": args.lam,
            "top_k": args.top_k,
            "n_rows": int(len(rows)),
            "lambda_policy": "penalise exec_score==0 only on the gated tasks",
        },
        "per_task": {},
    }

    for task in sorted(set(tasks[rows])):
        sub = rows[tasks[rows] == task]
        b = macro_recall(base_order, args.top_k, sub, idx, skill_ids, query_ids, gold)
        a = macro_recall(adj_order, args.top_k, sub, idx, skill_ids, query_ids, gold)
        report["per_task"][task] = {"n": int(len(sub)), "base": b, "adjusted": a, "delta": a - b}

    b_all = macro_recall(base_order, args.top_k, rows, idx, skill_ids, query_ids, gold)
    a_all = macro_recall(adj_order, args.top_k, rows, idx, skill_ids, query_ids, gold)
    report["overall"] = {"n": int(len(rows)), "base": b_all, "adjusted": a_all, "delta": a_all - b_all}
    report["exec_zero_share"] = {
        "corpus": float((exec_score == 0).mean()),
        f"topk_rows": float((exec_score[idx[rows]] == 0).mean()),
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
