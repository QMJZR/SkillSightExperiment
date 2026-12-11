#!/usr/bin/env python
"""Stage 2 — Route A Step 1: Function-level AST API coverage diagnostic on BigCodeBench.

Tests whether extracting fine-grained function/method calls via Python AST from
BigCodeBench reference answers separates gold skills from Functional Mismatch (FM)
candidates significantly better than the failed module-level coverage (0.501 vs 0.318),
and measures the Oracle reranking ceiling on top of family prior (Dense & SkillSight).
"""
from __future__ import annotations

import ast
import json
import math
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL = BASE / "标注"
SR = Path(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight\复现实验\SkillSight复现\third_party\SR-Agents-main"
)

COMMON_BUILTINS = {
    "len", "list", "dict", "str", "int", "float", "range", "zip", "enumerate",
    "print", "abs", "sum", "min", "max", "set", "tuple", "sorted", "isinstance",
    "open", "type", "bool", "round", "map", "filter", "any", "all", "next", "iter",
    "reversed", "chr", "ord", "hex", "bin", "oct", "pow", "divmod", "hash", "id",
    "repr", "format", "input", "super", "object", "ValueError", "TypeError",
    "KeyError", "IndexError", "RuntimeError", "Exception", "FileNotFoundError",
    "ZeroDivisionError", "AttributeError", "NotImplementedError",
    # ubiquitous container/str methods
    "append", "extend", "items", "keys", "values", "get", "join", "split",
    "strip", "lstrip", "rstrip", "lower", "upper", "replace", "startswith",
    "endswith", "read", "write", "close", "copy", "pop", "add", "update",
    "remove", "clear", "index", "count", "sort", "reverse", "insert", "find",
    "encode", "decode", "isdigit", "isalpha", "isalnum", "islower", "isupper",
    "title", "capitalize", "splitlines", "setdefault", "fromkeys",
}

IDENT_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")


def extract_ast_apis(code_prompt: str, answer: str) -> Tuple[Set[str], Set[str], bool]:
    """Return (leaf_func_names, qualified_calls, parsed_ok) from code_prompt + answer."""
    src = code_prompt.rstrip() + "\n" + answer
    try:
        tree = ast.parse(src)
    except SyntaxError:
        # Try indenting answer by 4 spaces if needed
        indented = "\n".join("    " + ln if ln.strip() else ln for ln in answer.splitlines())
        try:
            tree = ast.parse(code_prompt.rstrip() + "\n" + indented)
        except SyntaxError:
            return set(), set(), False

    alias_map: Dict[str, str] = {}
    from_map: Dict[str, str] = {}
    defined_funcs: Set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            defined_funcs.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                asname = alias.asname or alias.name.split(".")[0]
                alias_map[asname] = alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    continue
                asname = alias.asname or alias.name
                from_map[asname] = f"{mod}.{alias.name}" if mod else alias.name

    leaf_apis: Set[str] = set()
    qual_apis: Set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name):
            name = fn.id
            if name in COMMON_BUILTINS or name in defined_funcs or len(name) <= 1:
                continue
            leaf_apis.add(name.lower())
            if name in from_map:
                qual_apis.add(from_map[name].lower())
            else:
                qual_apis.add(name.lower())
        elif isinstance(fn, ast.Attribute):
            attr = fn.attr
            if attr in COMMON_BUILTINS or len(attr) <= 1:
                continue
            leaf_apis.add(attr.lower())
            # Resolve root chain if it starts with an imported alias
            chain = [attr]
            cur = fn.value
            while isinstance(cur, ast.Attribute):
                chain.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                root = cur.id
                if root in alias_map:
                    chain.append(alias_map[root])
                    qual_apis.add(".".join(reversed(chain)).lower())
                elif root in from_map:
                    chain.append(from_map[root])
                    qual_apis.add(".".join(reversed(chain)).lower())
                else:
                    qual_apis.add(attr.lower())
            else:
                qual_apis.add(attr.lower())

    return leaf_apis, qual_apis, True


def skill_token_set(skill: dict) -> Set[str]:
    txt = "\n".join(str(skill.get(k, "")) for k in ("name", "description", "content")).lower()
    return set(IDENT_RE.findall(txt))


def skill_code_token_set(skill: dict) -> Set[str]:
    content = str(skill.get("content", ""))
    blocks = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", content, re.S)
    code = "\n".join(blocks).lower()
    return set(IDENT_RE.findall(code))


def coverage(apis: Set[str], tokens: Set[str], idf: Dict[str, float] | None = None) -> float:
    if not apis:
        return float("nan")
    if idf is None:
        return sum(1 for a in apis if a in tokens) / len(apis)
    w_tot = sum(idf.get(a, 1.0) for a in apis)
    if w_tot <= 0:
        return 0.0
    return sum(idf.get(a, 1.0) for a in apis if a in tokens) / w_tot


def minmax_per_row(arr: np.ndarray) -> np.ndarray:
    lo = arr.min(axis=1, keepdims=True)
    hi = arr.max(axis=1, keepdims=True)
    denom = hi - lo
    return np.where(denom > 1e-8, (arr - lo) / np.where(denom > 1e-8, denom, 1.0), 0.5).astype(np.float32)


def main() -> None:
    print("[1/4] Loading corpus & BigCodeBench instances...")
    with zipfile.ZipFile(SR / "data" / "bench" / "corpus" / "corpus.json.zip") as zf:
        with zf.open("corpus.json") as fh:
            corpus = json.load(fh)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}

    inst = json.loads((SR / "data" / "bench" / "instances" / "bigcodebench.json").read_text(encoding="utf-8"))
    gold: Dict[str, Set[str]] = {}
    q_apis: Dict[str, Set[str]] = {}
    parsed_ok = 0
    empty_api = 0
    for item in inst:
        qid = str(item["instance_id"])
        gold[qid] = {str(g) for g in item.get("skill_annotations", [])}
        ed = item.get("eval_data", {})
        leaf, _, ok = extract_ast_apis(str(ed.get("code_prompt", "")), str(ed.get("answer", "")))
        if ok:
            parsed_ok += 1
        if not leaf:
            empty_api += 1
        q_apis[qid] = leaf

    print(f"      BigCodeBench n={len(inst)}, AST parsed={parsed_ok}/{len(inst)} ({parsed_ok/len(inst):.1%}), non-empty APIs={len(inst)-empty_api}")

    # Compute IDF of API tokens across the whole corpus
    print("[2/4] Building corpus token sets & API IDF...")
    all_target_apis = set().union(*q_apis.values())
    df_api: Counter = Counter()
    skill_toks_all: List[Set[str]] = []
    skill_toks_code: List[Set[str]] = []
    for s in corpus:
        t_all = skill_token_set(s) & all_target_apis
        t_code = skill_code_token_set(s) & all_target_apis
        skill_toks_all.append(t_all)
        skill_toks_code.append(t_code)
        df_api.update(t_all)

    n_docs = len(corpus)
    api_idf = {a: math.log((n_docs + 1.0) / (df_api.get(a, 0) + 1.0)) + 1.0 for a in all_target_apis}

    # Front 1: Gold vs FM separation (Pilot + Validation)
    print("[3/4] Evaluating Gold vs FM separation...")
    diag_rows = []
    for qid, gs in gold.items():
        apis = q_apis[qid]
        if not apis:
            continue
        for sid in gs:
            si = sid2idx.get(sid)
            if si is None:
                continue
            diag_rows.append({
                "source": "full_gold",
                "group": "gold",
                "qid": qid,
                "sid": sid,
                "n_api": len(apis),
                "cov_text": coverage(apis, skill_toks_all[si]),
                "cov_code": coverage(apis, skill_toks_code[si]),
                "cov_idf": coverage(apis, skill_toks_all[si], api_idf),
            })

    # Pilot FM (exact same set as api_coverage_diagnose.py)
    tax = pd.read_csv(AUD / "fm_taxonomy_pilot75.csv")
    tax = tax[tax["task"] == "bigcodebench"]
    pkey = pd.read_csv(LBL / "annotation_pilot_key.csv")
    pkey["pair_id"] = pkey["pair_id"].astype(str)
    p2sid = dict(zip(pkey["pair_id"], pkey["skill_id"].astype(str)))
    p2qid = dict(zip(pkey["pair_id"], pkey["query_id"].astype(str)))

    for _, r in tax.iterrows():
        pid = str(r["pair_id"])
        qid, sid = p2qid.get(pid), p2sid.get(pid)
        if not qid or not sid or qid not in q_apis or not q_apis[qid] or sid not in sid2idx:
            continue
        si = sid2idx[sid]
        apis = q_apis[qid]
        diag_rows.append({
            "source": "pilot_fm",
            "group": f"pilot_{r['fm_type_name']}",
            "qid": qid,
            "sid": sid,
            "n_api": len(apis),
            "cov_text": coverage(apis, skill_toks_all[si]),
            "cov_code": coverage(apis, skill_toks_code[si]),
            "cov_idf": coverage(apis, skill_toks_all[si], api_idf),
        })

    # Validation FM (bigcodebench confirmed FM in human_labels_corrected.csv)
    corr = pd.read_csv(AUD / "human_labels_corrected.csv")
    vkey = pd.read_csv(LBL / "annotation_validation_key.csv")
    vkey["pair_id"] = vkey["pair_id"].astype(str)
    v2sid = dict(zip(vkey["pair_id"], vkey["skill_id"].astype(str)))
    corr_bc = corr[(corr["task"] == "bigcodebench") & (corr["fm"].astype(str).str.lower().str.strip() == "yes")]
    for _, r in corr_bc.iterrows():
        pid = str(r["pair_id"])
        qid = str(r["query_id"])
        sid = v2sid.get(pid)
        if not sid or qid not in q_apis or not q_apis[qid] or sid not in sid2idx:
            continue
        si = sid2idx[sid]
        apis = q_apis[qid]
        diag_rows.append({
            "source": "val_fm",
            "group": "val_FM_all",
            "qid": qid,
            "sid": sid,
            "n_api": len(apis),
            "cov_text": coverage(apis, skill_toks_all[si]),
            "cov_code": coverage(apis, skill_toks_code[si]),
            "cov_idf": coverage(apis, skill_toks_all[si], api_idf),
        })

    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(AUD / "ast_api_coverage_diagnose.csv", index=False, encoding="utf-8-sig")

    # Compute AUROC: gold vs pilot API-missing, and gold vs val_FM_all
    gold_df = diag_df[diag_df["group"] == "gold"]
    auc_rows = []
    for fm_grp in ("pilot_核心 API/用法缺失", "val_FM_all"):
        sub_fm = diag_df[diag_df["group"] == fm_grp]
        if sub_fm.empty:
            continue
        for col in ("cov_text", "cov_code", "cov_idf"):
            y_true = np.concatenate([np.ones(len(gold_df)), np.zeros(len(sub_fm))])
            y_score = np.concatenate([gold_df[col].values, sub_fm[col].values])
            auc = float(roc_auc_score(y_true, y_score))
            auc_rows.append({
                "comparison": f"gold vs {fm_grp}",
                "metric": col,
                "gold_mean": float(gold_df[col].mean()),
                "fm_mean": float(sub_fm[col].mean()),
                "gap": float(gold_df[col].mean() - sub_fm[col].mean()),
                "auroc": auc,
            })
    auc_df = pd.DataFrame(auc_rows)

    # Front 2: Oracle AST API Reranking Ceiling on BigCodeBench (n=1,140) after Family Prior
    print("[4/4] Measuring Oracle AST API reranking ceiling on BigCodeBench (Dense & SkillSight)...")
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)

    rerank_rows = []
    for ret_name, npz_path in [
        ("Dense", LBL / "dense_top100_8k.npz"),
        ("SkillSight", AUD / "skillsight_top100.npz"),
    ]:
        d = np.load(npz_path, allow_pickle=True)
        qids = [str(q) for q in d["query_ids"]]
        tasks = np.array([str(t) for t in d["tasks"]])
        bc_rows = np.where(tasks == "bigcodebench")[0]
        idx_bc = d["indices"][bc_rows].astype(np.int32)
        raw_bc = d["scores"][bc_rows].astype(np.float32)
        norm_bc = minmax_per_row(raw_bc)
        qids_bc = [qids[r] for r in bc_rows]

        fam_match = (oof_fam[idx_bc] == "bigcodebench").astype(np.float32)
        # Compute AST cov matrices on Top-100
        cov_txt_mat = np.zeros_like(norm_bc, dtype=np.float32)
        cov_idf_mat = np.zeros_like(norm_bc, dtype=np.float32)
        for r, qid in enumerate(qids_bc):
            apis = q_apis.get(qid, set())
            if not apis:
                continue
            for c in range(idx_bc.shape[1]):
                si = int(idx_bc[r, c])
                cov_txt_mat[r, c] = coverage(apis, skill_toks_all[si])
                cov_idf_mat[r, c] = coverage(apis, skill_toks_all[si], api_idf)

        def eval_bc(sc_mat: np.ndarray) -> Tuple[float, float, float, float]:
            order = np.argsort(-sc_mat, axis=1)[:, :10]
            r1s, r5s, r10s, h10s = [], [], [], []
            for r, qid in enumerate(qids_bc):
                gs = gold.get(qid, set())
                if not gs:
                    continue
                top = idx_bc[r][order[r]]
                n_g = len(gs)
                r1s.append(len(gs & {skill_ids[top[0]]}) / n_g)
                r5s.append(len(gs & {skill_ids[j] for j in top[:5]}) / n_g)
                r10s.append(len(gs & {skill_ids[j] for j in top[:10]}) / n_g)
                h10s.append(1.0 if (gs & {skill_ids[j] for j in top[:10]}) else 0.0)
            return float(np.mean(r1s)), float(np.mean(r5s)), float(np.mean(r10s)), float(1.0 - np.mean(h10s))

        base_fam = norm_bc + 1.0 * fam_match
        configs = [
            ("0_base", raw_bc),
            ("1_family_oof", base_fam),
            ("2_fam+ast_cov(w=0.1)", base_fam + 0.1 * cov_txt_mat),
            ("3_fam+ast_cov(w=0.2)", base_fam + 0.2 * cov_txt_mat),
            ("4_fam+ast_cov(w=0.5)", base_fam + 0.5 * cov_txt_mat),
            ("5_fam+ast_idf(w=0.1)", base_fam + 0.1 * cov_idf_mat),
            ("6_fam+ast_idf(w=0.2)", base_fam + 0.2 * cov_idf_mat),
            ("7_fam+ast_idf(w=0.5)", base_fam + 0.5 * cov_idf_mat),
            ("8_fam+ast_idf(w=1.0)", base_fam + 1.0 * cov_idf_mat),
        ]
        for cname, smat in configs:
            r1, r5, r10, f10 = eval_bc(smat)
            rerank_rows.append({
                "retriever": ret_name,
                "variant": cname,
                "R@1": r1,
                "R@5": r5,
                "R@10": r10,
                "fail@10": f10,
            })

    rr_df = pd.DataFrame(rerank_rows)
    rr_df.to_csv(AUD / "ast_api_oracle_rerank.csv", index=False, encoding="utf-8-sig")

    # Build Markdown report
    grp_tbl = diag_df.groupby("group")[["cov_text", "cov_code", "cov_idf"]].agg(["count", "mean", "median"])
    md = [
        "# Stage 2 路线 A（Step 1）：BigCodeBench 函数级 AST API 覆盖度 Oracle 诊断",
        "",
        f"- AST 解析成功率：**{parsed_ok}/{len(inst)} ({parsed_ok/len(inst):.1%})**，含非空非内置函数级 API 的 query：**{len(inst)-empty_api}/{len(inst)}**。",
        f"- 对比基线（旧模块级匹配 `api_coverage_diagnose.py`）：gold `0.501` vs 核心 API 缺失 FM `0.318`（gap = `0.183`）。",
        "",
        "## 1. Gold vs FM 分布对比",
        "",
        "| 组别 | n | 文本覆盖均值 (中位) | 代码块覆盖均值 (中位) | IDF 加权覆盖均值 (中位) |",
        "|---|---:|---:|---:|---:|",
    ]
    for grp, r in grp_tbl.iterrows():
        n = int(r[("cov_text", "count")])
        md.append(
            f"| `{grp}` | {n} | {r[('cov_text','mean')]:.3f} ({r[('cov_text','median')]:.3f}) | "
            f"{r[('cov_code','mean')]:.3f} ({r[('cov_code','median')]:.3f}) | "
            f"{r[('cov_idf','mean')]:.3f} ({r[('cov_idf','median')]:.3f}) |"
        )

    md += [
        "",
        "## 2. 区分度汇总（Gap 与 AUROC）",
        "",
        "| 对比 | 特征 | Gold 均值 | FM 均值 | Gap | AUROC |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, r in auc_df.iterrows():
        md.append(
            f"| `{r['comparison']}` | `{r['metric']}` | {r['gold_mean']:.3f} | {r['fm_mean']:.3f} | "
            f"{r['gap']:+.3f} | **{r['auroc']:.3f}** |"
        )

    md += [
        "",
        "## 3. 叠加族先验后的 Oracle 重排上界（BigCodeBench n=1,140）",
        "",
        "| 检索器 | 变体 | R@1 | R@5 | R@10 | ΔR@10 (vs fam) | fail@10 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ret in ("Dense", "SkillSight"):
        sub = rr_df[rr_df["retriever"] == ret]
        fam_r10 = float(sub[sub["variant"] == "1_family_oof"].iloc[0]["R@10"])
        for _, r in sub.iterrows():
            delta = float(r["R@10"]) - fam_r10
            md.append(
                f"| {ret} | `{r['variant']}` | {r['R@1']:.4f} | {r['R@5']:.4f} | **{r['R@10']:.4f}** | "
                f"{delta:+.4f} | {r['fail@10']:.1%} |"
            )

    out_md = AUD / "ast_api_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"\nSaved: {out_md}")


if __name__ == "__main__":
    main()
