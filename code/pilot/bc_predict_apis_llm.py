#!/usr/bin/env python
"""Stage 2 — Route A Step 2: Inference-time LLM prediction of function-level APIs
for BigCodeBench queries, followed by leak-free AST/code symbol matching and rerank eval.

Strictly leak-free: the LLM sees ONLY the benchmark `question` (never `answer` or `test`).
Reads API credentials from `llm/providers.json` (never hardcodes keys).
Supports resume by `query_id` and concurrent workers.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

# Reuse AST Oracle extractor & common builtins for evaluation comparison only
from ast_api_diagnose import (
    COMMON_BUILTINS,
    coverage,
    extract_ast_apis,
    minmax_per_row,
    skill_code_token_set,
    skill_token_set,
)

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL = BASE / "标注"
SR = Path(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight\复现实验\SkillSight复现\third_party\SR-Agents-main"
)

SYSTEM_PROMPT = (
    "You are a Python API analyzer. Given a Python programming task description "
    "(which may include starter imports and a function signature), predict the specific "
    "non-builtin Python library functions, classes, and methods that a concise, idiomatic "
    "reference solution will call.\n"
    'Return ONLY a JSON object: {"apis": ["name1", "name2", ...]}.\n'
    "Rules:\n"
    "- Output 4 to 14 lowercase leaf function/method/class names (e.g., for plt.subplots "
    'output "subplots", for pd.DataFrame output "dataframe", for socket.gethostbyaddr '
    'output "gethostbyaddr").\n'
    "- Exclude basic Python builtins and trivial container/string methods (len, list, dict, "
    "str, int, float, range, sum, min, max, zip, enumerate, sorted, open, print, append, "
    "split, join, strip, items, keys, values, get).\n"
    "- Output valid JSON only, no markdown fences or extra prose."
)

BUILTIN_LOWER = {x.lower() for x in COMMON_BUILTINS}


def load_provider_cfg(config_path: Path, provider: str, model_override: str = "") -> dict:
    cfg_all = json.loads(config_path.read_text(encoding="utf-8"))
    if provider not in cfg_all:
        raise ValueError(f"Provider '{provider}' not found in {config_path}. Available: {list(cfg_all)}")
    cfg = dict(cfg_all[provider])
    if model_override:
        cfg["model"] = model_override
    api_key = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
    if not api_key:
        raise RuntimeError(f"Missing API key for provider '{provider}' in {config_path}")
    cfg["_resolved_key"] = api_key
    return cfg


def parse_api_list(text: str) -> List[str]:
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    apis_raw = []
    if start != -1 and end > start:
        obj = json.loads(raw[start : end + 1])
        apis_raw = obj.get("apis", [])
    else:
        # fallback: try list
        ls, le = raw.find("["), raw.rfind("]")
        if ls != -1 and le > ls:
            apis_raw = json.loads(raw[ls : le + 1])
        else:
            raise ValueError(f"No JSON found in: {raw[:120]}")

    cleaned = []
    seen = set()
    for item in apis_raw:
        s = str(item).strip().lower()
        if not s:
            continue
        # take leaf if qualified (e.g. plt.subplots -> subplots)
        leaf = s.split(".")[-1].rstrip("()")
        if not re.match(r"^[a-z_][a-z0-9_]*$", leaf):
            continue
        if leaf in BUILTIN_LOWER or len(leaf) <= 1:
            continue
        if leaf not in seen:
            seen.add(leaf)
            cleaned.append(leaf)
    return cleaned


def call_llm_for_apis(cfg: dict, question: str) -> List[str]:
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {cfg['_resolved_key']}",
        "Content-Type": "application/json",
    }
    headers.update(cfg.get("headers") or {})
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question[:3500]},
        ],
        "temperature": 0.0,
        "max_tokens": int(cfg.get("max_tokens", 1500)),
    }
    if cfg.get("extra_body"):
        payload.update(cfg["extra_body"])

    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            if not content.strip():
                raise ValueError("Empty content (reasoning may have consumed max_tokens)")
            return parse_api_list(content)
        except Exception as exc:
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def evaluate_predictions(
    pred_map: Dict[str, Set[str]],
    split_label: str,
    target_qids: Set[str],
    out_prefix: str,
) -> None:
    print(f"\n=== Evaluating predicted APIs ({split_label}, n_pred={len(pred_map & target_qids if isinstance(pred_map, set) else set(pred_map) & target_qids)}) ===")
    with zipfile.ZipFile(SR / "data" / "bench" / "corpus" / "corpus.json.zip") as zf:
        with zf.open("corpus.json") as fh:
            corpus = json.load(fh)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}

    inst = json.loads((SR / "data" / "bench" / "instances" / "bigcodebench.json").read_text(encoding="utf-8"))
    gold: Dict[str, Set[str]] = {}
    oracle_apis: Dict[str, Set[str]] = {}
    for item in inst:
        qid = str(item["instance_id"])
        gold[qid] = {str(g) for g in item.get("skill_annotations", [])}
        ed = item.get("eval_data", {})
        leaf, _, _ = extract_ast_apis(str(ed.get("code_prompt", "")), str(ed.get("answer", "")))
        oracle_apis[qid] = leaf

    # 1. Prediction quality vs Oracle AST APIs
    precs, recs, f1s, sizes = [], [], [], []
    for qid in sorted(target_qids):
        p = pred_map.get(qid, set())
        o = oracle_apis.get(qid, set())
        sizes.append(len(p))
        if not o:
            continue
        inter = len(p & o)
        pr = inter / len(p) if p else 0.0
        rc = inter / len(o)
        f1 = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
        precs.append(pr)
        recs.append(rc)
        f1s.append(f1)

    print(
        f"Prediction vs Oracle AST: avg_pred={np.mean(sizes):.1f}, "
        f"Precision={np.mean(precs):.3f}, Recall={np.mean(recs):.3f}, F1={np.mean(f1s):.3f}"
    )

    # Build corpus token sets & IDF over predicted APIs
    all_pred_apis = set().union(*(pred_map[q] for q in target_qids if q in pred_map)) if target_qids else set()
    df_api: Counter = Counter()
    skill_toks_all: List[Set[str]] = []
    skill_toks_code: List[Set[str]] = []
    for s in corpus:
        t_all = skill_token_set(s) & all_pred_apis
        t_code = skill_code_token_set(s) & all_pred_apis
        skill_toks_all.append(t_all)
        skill_toks_code.append(t_code)
        df_api.update(t_all)
    n_docs = len(corpus)
    api_idf = {a: math.log((n_docs + 1.0) / (df_api.get(a, 0) + 1.0)) + 1.0 for a in all_pred_apis}

    # 2. Gold vs Validation FM AUROC using PREDICTED APIs
    gold_rows = []
    for qid in target_qids:
        apis = pred_map.get(qid, set())
        if not apis:
            continue
        for sid in gold.get(qid, set()):
            si = sid2idx.get(sid)
            if si is None:
                continue
            gold_rows.append({
                "cov_text": coverage(apis, skill_toks_all[si]),
                "cov_code": coverage(apis, skill_toks_code[si]),
                "cov_idf": coverage(apis, skill_toks_all[si], api_idf),
            })
    gdf = pd.DataFrame(gold_rows)

    corr = pd.read_csv(AUD / "human_labels_corrected.csv")
    vkey = pd.read_csv(LBL / "annotation_validation_key.csv")
    vkey["pair_id"] = vkey["pair_id"].astype(str)
    v2sid = dict(zip(vkey["pair_id"], vkey["skill_id"].astype(str)))
    corr_bc = corr[(corr["task"] == "bigcodebench") & (corr["fm"].astype(str).str.lower().str.strip() == "yes")]
    fm_rows = []
    for _, r in corr_bc.iterrows():
        qid = str(r["query_id"])
        if qid not in target_qids:
            continue
        sid = v2sid.get(str(r["pair_id"]))
        apis = pred_map.get(qid, set())
        if not sid or not apis or sid not in sid2idx:
            continue
        si = sid2idx[sid]
        fm_rows.append({
            "cov_text": coverage(apis, skill_toks_all[si]),
            "cov_code": coverage(apis, skill_toks_code[si]),
            "cov_idf": coverage(apis, skill_toks_all[si], api_idf),
        })
    fdf = pd.DataFrame(fm_rows)

    auc_lines = []
    if not gdf.empty and not fdf.empty:
        print(f"\nGold (n={len(gdf)}) vs Val FM (n={len(fdf)}) using PREDICTED APIs:")
        for col in ("cov_text", "cov_code", "cov_idf"):
            y_true = np.concatenate([np.ones(len(gdf)), np.zeros(len(fdf))])
            y_score = np.concatenate([gdf[col].values, fdf[col].values])
            auc = float(roc_auc_score(y_true, y_score))
            line = f"  {col:8s}: gold={gdf[col].mean():.3f}  fm={fdf[col].mean():.3f}  gap={gdf[col].mean()-fdf[col].mean():+.3f}  AUROC={auc:.3f}"
            print(line)
            auc_lines.append((col, float(gdf[col].mean()), float(fdf[col].mean()), auc))

    # 3. Reranking gain on top of family_oof on target_qids (Dense & SkillSight)
    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    rr_rows = []
    for ret_name, npz_path in [
        ("Dense", LBL / "dense_top100_8k.npz"),
        ("SkillSight", AUD / "skillsight_top100.npz"),
    ]:
        d = np.load(npz_path, allow_pickle=True)
        qids = [str(q) for q in d["query_ids"]]
        sel_rows = np.array([i for i, q in enumerate(qids) if q in target_qids], dtype=np.int32)
        idx_sub = d["indices"][sel_rows].astype(np.int32)
        raw_sub = d["scores"][sel_rows].astype(np.float32)
        norm_sub = minmax_per_row(raw_sub)
        qids_sub = [qids[r] for r in sel_rows]
        fam_match = (oof_fam[idx_sub] == "bigcodebench").astype(np.float32)

        cov_code_mat = np.zeros_like(norm_sub, dtype=np.float32)
        cov_txt_mat = np.zeros_like(norm_sub, dtype=np.float32)
        cov_idf_mat = np.zeros_like(norm_sub, dtype=np.float32)
        for r, qid in enumerate(qids_sub):
            apis = pred_map.get(qid, set())
            if not apis:
                continue
            for c in range(idx_sub.shape[1]):
                si = int(idx_sub[r, c])
                cov_code_mat[r, c] = coverage(apis, skill_toks_code[si])
                cov_txt_mat[r, c] = coverage(apis, skill_toks_all[si])
                cov_idf_mat[r, c] = coverage(apis, skill_toks_all[si], api_idf)

        def eval_sub(sc_mat: np.ndarray) -> Tuple[float, float, float, float]:
            order = np.argsort(-sc_mat, axis=1)[:, :10]
            r1s, r5s, r10s, h10s = [], [], [], []
            for r, qid in enumerate(qids_sub):
                gs = gold.get(qid, set())
                if not gs:
                    continue
                top = idx_sub[r][order[r]]
                n_g = len(gs)
                r1s.append(len(gs & {skill_ids[top[0]]}) / n_g)
                r5s.append(len(gs & {skill_ids[j] for j in top[:5]}) / n_g)
                r10s.append(len(gs & {skill_ids[j] for j in top[:10]}) / n_g)
                h10s.append(1.0 if (gs & {skill_ids[j] for j in top[:10]}) else 0.0)
            return float(np.mean(r1s)), float(np.mean(r5s)), float(np.mean(r10s)), float(1.0 - np.mean(h10s))

        base_fam = norm_sub + 1.0 * fam_match
        configs = [
            ("0_base", raw_sub),
            ("1_family_oof", base_fam),
            ("2_fam+pred_code(w=0.1)", base_fam + 0.1 * cov_code_mat),
            ("3_fam+pred_code(w=0.2)", base_fam + 0.2 * cov_code_mat),
            ("4_fam+pred_code(w=0.5)", base_fam + 0.5 * cov_code_mat),
            ("5_fam+pred_text(w=0.2)", base_fam + 0.2 * cov_txt_mat),
            ("6_fam+pred_text(w=0.5)", base_fam + 0.5 * cov_txt_mat),
            ("7_fam+pred_idf(w=0.2)", base_fam + 0.2 * cov_idf_mat),
            ("8_fam+pred_idf(w=0.5)", base_fam + 0.5 * cov_idf_mat),
        ]
        for cname, smat in configs:
            r1, r5, r10, f10 = eval_sub(smat)
            rr_rows.append({"retriever": ret_name, "variant": cname, "R@1": r1, "R@5": r5, "R@10": r10, "fail@10": f10})

    rr_df = pd.DataFrame(rr_rows)
    rr_df.to_csv(AUD / f"{out_prefix}_rerank.csv", index=False, encoding="utf-8-sig")

    md = [
        f"# Stage 2 路线 A（Step 2）：推理期 LLM 函数级 API 预测评测（{split_label}）",
        "",
        f"- 样本规模：`n={len(target_qids)}` 条 BigCodeBench query（严格零答案泄漏，仅输入 `question`）。",
        f"- 对比 AST Oracle 预测质量：平均预测 `{np.mean(sizes):.1f}` 个 API，Precision = `{np.mean(precs):.3f}`，Recall = `{np.mean(recs):.3f}`，F1 = `{np.mean(f1s):.3f}`。",
        "",
        "## 1. Gold vs Validation FM 区分度（推理期预测 API）",
        "",
        "| 特征 | Gold 均值 | Val FM 均值 | Gap | AUROC |",
        "|---|---:|---:|---:|---:|",
    ]
    for col, gm, fm, auc in auc_lines:
        md.append(f"| `{col}` | {gm:.3f} | {fm:.3f} | {gm-fm:+.3f} | **{auc:.3f}** |")

    md += [
        "",
        f"## 2. 叠加族先验后的重排净增益（{split_label}）",
        "",
        "| 检索器 | 变体 | R@1 | R@5 | R@10 | ΔR@10 (vs fam) | fail@10 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ret in ("Dense", "SkillSight"):
        sub = rr_df[rr_df["retriever"] == ret]
        fam_r10 = float(sub[sub["variant"] == "1_family_oof"].iloc[0]["R@10"])
        for _, r in sub.iterrows():
            md.append(
                f"| {ret} | `{r['variant']}` | {r['R@1']:.4f} | {r['R@5']:.4f} | **{r['R@10']:.4f}** | "
                f"{float(r['R@10'])-fam_r10:+.4f} | {r['fail@10']:.1%} |"
            )

    out_md = AUD / f"{out_prefix}_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"\nSaved: {out_md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(BASE / "llm" / "providers.json"))
    ap.add_argument("--provider", default="deepseek", help="Provider key in providers.json (deepseek or glm)")
    ap.add_argument("--model", default="", help="Optional model override (e.g. glm-5.3-flash)")
    ap.add_argument("--split", choices=["val", "all"], default="val")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-jsonl", default=str(AUD / "bc_predicted_apis.jsonl"))
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    inst = json.loads((SR / "data" / "bench" / "instances" / "bigcodebench.json").read_text(encoding="utf-8"))
    qmap = {str(x["instance_id"]): str(x.get("question", "")) for x in inst}

    if args.split == "val":
        ps = pd.read_csv(LBL / "pilot_sample.csv")
        ps["query_id"] = ps["query_id"].astype(str)
        target_qids = set(ps[(ps["split"] == "validation") & (ps["task"] == "bigcodebench")]["query_id"])
    else:
        target_qids = set(qmap.keys())

    out_path = Path(args.out_jsonl)
    pred_map: Dict[str, Set[str]] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("ok") and isinstance(obj.get("apis"), list):
                pred_map[str(obj["query_id"])] = set(obj["apis"])

    todo = sorted(q for q in target_qids if q not in pred_map)
    print(f"Split={args.split}: target={len(target_qids)}, cached={len(target_qids)-len(todo)}, todo={len(todo)}")

    if not args.eval_only and todo:
        cfg = load_provider_cfg(Path(args.config), args.provider, args.model)
        print(f"Calling provider={args.provider}, model={cfg['model']}, workers={args.workers}...")
        lock = threading.Lock()
        done_cnt = 0
        err_cnt = 0
        t0 = time.time()

        def work(qid: str):
            apis = call_llm_for_apis(cfg, qmap[qid])
            return qid, apis

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex, out_path.open("a", encoding="utf-8") as fh:
            futs = {ex.submit(work, qid): qid for qid in todo}
            for fut in as_completed(futs):
                qid = futs[fut]
                try:
                    _, apis = fut.result()
                    rec = {"query_id": qid, "ok": True, "apis": apis, "model": cfg["model"]}
                    with lock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        pred_map[qid] = set(apis)
                        done_cnt += 1
                        if done_cnt % 20 == 0 or done_cnt == len(todo):
                            print(f"  progress: {done_cnt}/{len(todo)} ok, {err_cnt} err ({time.time()-t0:.1f}s)", flush=True)
                except Exception as exc:
                    with lock:
                        err_cnt += 1
                        print(f"  ERROR {qid}: {exc}", flush=True)

    prefix = f"bc_pred_api_{args.split}"
    evaluate_predictions(pred_map, f"bigcodebench_{args.split}", target_qids, prefix)


if __name__ == "__main__":
    main()
