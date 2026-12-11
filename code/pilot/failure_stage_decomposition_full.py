#!/usr/bin/env python
"""Unified failure stage decomposition for BOTH Dense and SkillSight.

Addresses the handover gap (Section 8.2 #5): merges SkillSight + family prior
(both OOF-predicted and Oracle true-ID, with normalized and raw penalties)
directly into the same failure-stage decomposition table as Dense.
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL = BASE / "标注"
SR = Path(r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight\复现实验\SkillSight复现\third_party\SR-Agents-main")
TASKS = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]


def true_family(sid: str) -> str:
    for t in TASKS:
        if sid.startswith(t + "_"):
            return t
    return "web"


def minmax_per_row(arr: np.ndarray) -> np.ndarray:
    lo = arr.min(axis=1, keepdims=True)
    hi = arr.max(axis=1, keepdims=True)
    denom = hi - lo
    return np.where(denom > 1e-8, (arr - lo) / np.where(denom > 1e-8, denom, 1.0), 0.5).astype(np.float32)


def main() -> None:
    with zipfile.ZipFile(SR / "data" / "bench" / "corpus" / "corpus.json.zip") as zf:
        with zf.open("corpus.json") as fh:
            corpus = json.load(fh)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    true_fam = np.array([true_family(s) for s in skill_ids])

    oof_cache = AUD / "_oof_pred_families_5fold.npy"
    if not oof_cache.exists():
        raise FileNotFoundError(f"Run rerank.py first to generate {oof_cache}")
    pred_fam = np.load(oof_cache, allow_pickle=True).astype(str)

    ex = np.zeros(len(corpus), dtype=np.float32)
    for i, s in enumerate(corpus):
        t = str(s.get("content", ""))
        b = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", t, re.S)
        c = "\n".join(b)
        ex[i] = (
            len(re.findall(r"\bdef\s+\w+\s*\(", t))
            + len(re.findall(r"^\s*(?:import|from)\s+\w+", t, re.M))
            + min(len(re.findall(r"^\s*(?:[a-zA-Z_][\w\.]*\s*=|return\b|if\b|for\b|with\b)", c, re.M)), 20) / 5.0
        )

    gold = {}
    for task in TASKS:
        inst = json.loads((SR / "data" / "bench" / "instances" / f"{task}.json").read_text(encoding="utf-8"))
        for x in inst:
            gold[str(x["instance_id"])] = {str(g) for g in x.get("skill_annotations", [])}

    sample = pd.read_csv(LBL / "pilot_sample.csv")
    sample["query_id"] = sample["query_id"].astype(str)
    pilot_qids = set(sample[sample["split"] == "pilot"]["query_id"])

    def eval_rows(order, rows, idx, qids):
        recalls, hits = [], []
        for r in rows:
            gs = gold.get(qids[r], set())
            if not gs:
                continue
            top = idx[r][order[r][:10]]
            cand = {skill_ids[j] for j in top}
            recalls.append(len(gs & cand) / len(gs))
            hits.append(1.0 if (gs & cand) else 0.0)
        return float(np.mean(recalls)), float(np.mean(hits))

    out_rows = []
    for ret_name, npz_path in [
        ("Dense", LBL / "dense_top100_8k.npz"),
        ("SkillSight", AUD / "skillsight_top100.npz"),
    ]:
        d = np.load(npz_path, allow_pickle=True)
        qids = [str(q) for q in d["query_ids"]]
        tasks = np.array([str(t) for t in d["tasks"]])
        idx = d["indices"].astype(np.int32)
        raw = d["scores"].astype(np.float32)
        norm = minmax_per_row(raw)

        rows_all = np.arange(len(qids))
        rows_pilot = np.array([i for i, q in enumerate(qids) if q in pilot_qids], dtype=np.int32)
        bc = tasks == "bigcodebench"
        rows_bc = np.where(bc)[0]

        fam_pen_oof = (pred_fam[idx] != tasks[:, None]).astype(np.float32)
        fam_pen_oracle = (true_fam[idx] != tasks[:, None]).astype(np.float32)
        exec_pen = (ex[idx] == 0).astype(np.float32)

        # Normalize score scale so lam=1.0 puts all same-family candidates cleanly above cross-family
        s_fam_oof = norm - 1.0 * fam_pen_oof
        s_fam_oof_exec = s_fam_oof.copy()
        s_fam_oof_exec[bc] -= 0.05 * exec_pen[bc]

        s_fam_ora = norm - 1.0 * fam_pen_oracle
        s_fam_ora_exec = s_fam_ora.copy()
        s_fam_ora_exec[bc] -= 0.05 * exec_pen[bc]

        layers = [
            ("0_baseline", raw),
            ("1a_family_oof", s_fam_oof),
            ("2a_family_oof+exec", s_fam_oof_exec),
            ("1b_family_oracle", s_fam_ora),
            ("2b_family_oracle+exec", s_fam_ora_exec),
        ]

        for lname, sc in layers:
            order = np.argsort(-sc, axis=1)
            # True top-5 generic share on bigcodebench using actual reranked order
            top5_bc = np.take_along_axis(idx[rows_bc], order[rows_bc][:, :5], axis=1)
            bc_generic_top5 = float((ex[top5_bc] == 0).mean())
            for scope, rows in (("all_5400", rows_all), ("pilot_100", rows_pilot), ("bigcodebench_1140", rows_bc)):
                r10, h10 = eval_rows(order, rows, idx, qids)
                out_rows.append({
                    "retriever": ret_name,
                    "scope": scope,
                    "layer": lname,
                    "n": int(len(rows)),
                    "R@10": r10,
                    "H@10": h10,
                    "fail@10": 1.0 - h10,
                    "bc_generic_top5": bc_generic_top5 if scope == "bigcodebench_1140" else float("nan"),
                })

    df = pd.DataFrame(out_rows)
    out_csv = AUD / "failure_stage_decomposition_dense_vs_skillsight.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    md = [
        "# Dense vs SkillSight 统一失败分层对照表",
        "",
        "采用统一归一化分数尺度（`s_norm ∈ [0,1]`，跨族惩罚 `λ=1.0`，代码可执行性惩罚 `λ=0.05` 仅限 `bigcodebench`），将 SkillSight + 族先验正式并入失败分层体系。",
        "",
        "## 全量 5,400 queries",
        "",
        "| 检索器 | 层级 | R@10 | ΔR@10 | H@10 | fail@10 | 失败降幅占比 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    sub_all = df[df["scope"] == "all_5400"]
    for ret in ("Dense", "SkillSight"):
        g = sub_all[sub_all["retriever"] == ret]
        b_r10 = float(g.iloc[0]["R@10"])
        b_fail = float(g.iloc[0]["fail@10"])
        for _, r in g.iterrows():
            fail_red = (b_fail - float(r["fail@10"])) / b_fail if b_fail > 0 else 0.0
            md.append(
                f"| {ret} | `{r['layer']}` | {r['R@10']:.4f} | {r['R@10']-b_r10:+.4f} | "
                f"{r['H@10']:.4f} | {r['fail@10']:.1%} | {fail_red:.1%} |"
            )

    md += [
        "",
        "## BigCodeBench (n=1,140) 含 Top-5 泛化技能占比",
        "",
        "| 检索器 | 层级 | R@10 | fail@10 | Top-5 泛化占比 (`exec==0`) |",
        "|---|---|---:|---:|---:|",
    ]
    sub_bc = df[df["scope"] == "bigcodebench_1140"]
    for _, r in sub_bc.iterrows():
        md.append(
            f"| {r['retriever']} | `{r['layer']}` | {r['R@10']:.4f} | {r['fail@10']:.1%} | {r['bc_generic_top5']:.1%} |"
        )

    out_md = AUD / "failure_stage_decomposition_dense_vs_skillsight.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    print(f"\nSaved: {out_csv}\nSaved: {out_md}")


if __name__ == "__main__":
    main()
