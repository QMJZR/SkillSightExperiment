#!/usr/bin/env python
"""Stage 3: External Validity & Candidate-Pool Boundary Validation on ToolRet (ACL 2025).

Compares two controlled candidate-pool regimes on the same 1,252 external tool-retrieval queries
(6 code/reasoning sub-benchmarks from ToolRet):
  - Regime A (Clean / Balanced Pool): ToolRet-Code only (3,794 tools, 0.0% web distractors)
  - Regime B (Web-Polluted Pool)    : ToolRet-Code + ToolRet-Web (41,086 tools, 90.8% web distractors)

Evaluates:
  - Stage 0: Base TF-IDF Cosine Top-100 retrieval
  - Stage 1: + 5-fold OOF text-predicted Domain/Family Prior (zero ID leakage)
  - Stage 2: + LLM Structured Functional Slot Matching (stratified 120-query x Top-10 pilot)

Tests the core boundary hypothesis from SRA-Bench:
  Does Stage 1 (domain mismatch) dominate ONLY when the candidate pool is heavily polluted
  by cross-domain/web distractors, whereas Stage 2 (functional matching) becomes the primary
  bottleneck in a clean/balanced pool?
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
EXT = BASE / "outputs" / "external_toolret"

QUERY_FILES = {
    "gorilla_huggingface": "q_gorilla_hf.parquet",
    "gorilla_pytorch": "q_gorilla_pytorch.parquet",
    "gorilla_tensor": "q_gorilla_tensor.parquet",
    "craft_Math_algebra": "q_craft_math.parquet",
    "craft_Tabmwp": "q_craft_tabmwp.parquet",
    "craft_Vqa": "q_craft_vqa.parquet",
}

SLOT_SYSTEM_PROMPT = (
    "You are a strict functional compatibility evaluator for LLM tools/APIs.\n"
    "Given a user query and a candidate tool documentation, score functional compatibility "
    "on three independent slots (each an integer 0, 1, or 2):\n"
    "- action: Does the tool provide the EXACT core API, operation, model, or computation needed? "
    "(2=exact/complete, 1=partially related, 0=wrong operation/generic)\n"
    "- input_source: Does the tool match the required framework, modality, domain, or inputs? "
    "(2=exact match, 1=partial, 0=wrong framework/domain)\n"
    "- output_contract: Does the tool satisfy the required output type or constraints? "
    "(2=matches, 1=partial/unspecified, 0=incompatible)\n"
    'Return ONLY a compact JSON object: {"action": 0|1|2, "input_source": 0|1|2, "output_contract": 0|1|2}.'
)


def minmax_per_row(arr: np.ndarray) -> np.ndarray:
    lo = arr.min(axis=1, keepdims=True)
    hi = arr.max(axis=1, keepdims=True)
    denom = hi - lo
    return np.where(denom > 1e-8, (arr - lo) / np.where(denom > 1e-8, denom, 1.0), 0.5).astype(np.float32)


def load_queries() -> Tuple[List[str], np.ndarray, List[str], Dict[str, Set[str]]]:
    qids, tasks, qtexts = [], [], []
    gold: Dict[str, Set[str]] = {}
    for fam, fname in QUERY_FILES.items():
        df = pd.read_parquet(EXT / fname)
        for idx_i, row in df.iterrows():
            qid = f"{fam}__{row['id']}_{idx_i}"
            lbls = json.loads(row["labels"]) if isinstance(row["labels"], str) else row["labels"]
            gs = {str(x["id"]) for x in lbls if isinstance(x, dict) and x.get("id")}
            if not gs:
                continue
            qids.append(qid)
            tasks.append(fam)
            qtexts.append(str(row["query"]))
            gold[qid] = gs
    return qids, np.array(tasks), qtexts, gold


def retrieve_top100_tfidf(docs: List[str], queries: List[str], top_k: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    vec = TfidfVectorizer(max_features=80000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_doc = vec.fit_transform(docs)
    X_q = vec.transform(queries)
    n_q = X_q.shape[0]
    idx_out = np.zeros((n_q, top_k), dtype=np.int32)
    sc_out = np.zeros((n_q, top_k), dtype=np.float32)

    batch = 256
    for s in range(0, n_q, batch):
        e = min(s + batch, n_q)
        sim = (X_q[s:e] @ X_doc.T).toarray().astype(np.float32)
        part = np.argpartition(-sim, kth=top_k, axis=1)[:, :top_k]
        rows = np.arange(e - s)[:, None]
        part_sc = sim[rows, part]
        ord_in = np.argsort(-part_sc, axis=1)
        idx_out[s:e] = part[rows, ord_in]
        sc_out[s:e] = part_sc[rows, ord_in]
    return idx_out, sc_out


def oof_family_predict(docs: List[str], true_fam: np.ndarray, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path, allow_pickle=True).astype(str)
        if len(arr) == len(docs):
            return arr
    vec = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(docs)
    clf = LogisticRegression(max_iter=1500, class_weight="balanced", n_jobs=-1)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    pred = cross_val_predict(clf, X, true_fam, cv=skf, n_jobs=1).astype(str)
    np.save(cache_path, pred)
    return pred


def eval_metrics(
    order: np.ndarray,
    rows: np.ndarray,
    idx: np.ndarray,
    tool_ids: List[str],
    qids: List[str],
    gold: Dict[str, Set[str]],
    true_fam: np.ndarray,
    tasks: np.ndarray,
) -> dict:
    r1s, r5s, r10s, h10s, mrrs, same_fam5 = [], [], [], [], [], []
    for r in rows:
        gs = gold[qids[r]]
        top = idx[r][order[r][:10]]
        n_g = len(gs)
        r1s.append(len(gs & {tool_ids[top[0]]}) / n_g)
        r5s.append(len(gs & {tool_ids[j] for j in top[:5]}) / n_g)
        r10s.append(len(gs & {tool_ids[j] for j in top[:10]}) / n_g)
        h10s.append(1.0 if (gs & {tool_ids[j] for j in top[:10]}) else 0.0)
        same_fam5.append(float(np.mean(true_fam[top[:5]] == tasks[r])))
        rr = 0.0
        for rk, j in enumerate(top, 1):
            if tool_ids[j] in gs:
                rr = 1.0 / rk
                break
        mrrs.append(rr)
    return {
        "n": int(len(r10s)),
        "R@1": float(np.mean(r1s)),
        "R@5": float(np.mean(r5s)),
        "R@10": float(np.mean(r10s)),
        "MRR@10": float(np.mean(mrrs)),
        "fail@10": float(1.0 - np.mean(h10s)),
        "top5_same_fam": float(np.mean(same_fam5)),
    }


def call_slot_llm(cfg: dict, query: str, doc: str) -> Tuple[int, int, int]:
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['_resolved_key']}", "Content-Type": "application/json"}
    headers.update(cfg.get("headers") or {})
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": SLOT_SYSTEM_PROMPT},
            {"role": "user", "content": f"[QUERY]\n{query[:1200]}\n\n[TOOL DOC]\n{doc[:1600]}"},
        ],
        "temperature": 0.0,
        "max_tokens": 160,
    }
    if cfg.get("extra_body"):
        payload.update(cfg["extra_body"])
    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            txt = (resp.json()["choices"][0]["message"].get("content") or "").strip()
            txt = re.sub(r"^```(?:json)?\s*", "", txt)
            txt = re.sub(r"\s*```$", "", txt)
            s, e = txt.find("{"), txt.rfind("}")
            obj = json.loads(txt[s : e + 1])
            vals = (int(obj["action"]), int(obj["input_source"]), int(obj["output_contract"]))
            if all(v in (0, 1, 2) for v in vals):
                return vals
            raise ValueError(f"bad vals {vals}")
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-slot-pilot", action="store_true", help="Run 120-query x Top-10 LLM slot reranking pilot")
    ap.add_argument("--config", default=str(BASE / "llm" / "providers.json"))
    ap.add_argument("--provider", default="glm")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    print("[1/4] Loading ToolRet queries and tool pools...")
    qids, tasks, qtexts, gold = load_queries()
    tc = pd.read_parquet(EXT / "tools_code.parquet")
    tw = pd.read_parquet(EXT / "tools_web.parquet")

    code_ids = tc["id"].astype(str).tolist()
    code_docs = tc["documentation"].astype(str).tolist()
    code_fams = np.array([sid.rsplit("_tool_", 1)[0] for sid in code_ids])

    web_ids = tw["id"].astype(str).tolist()
    web_docs = tw["documentation"].astype(str).tolist()
    web_fams = np.array(["web"] * len(web_ids))

    regimes = [
        ("RegimeA_CleanCode", code_ids, code_docs, code_fams, 0.0),
        ("RegimeB_WebPolluted", code_ids + web_ids, code_docs + web_docs, np.concatenate([code_fams, web_fams]), len(web_ids) / (len(code_ids) + len(web_ids))),
    ]

    # Stratified 120-query pilot sample (20 per sub-benchmark, seed=0)
    rng = np.random.default_rng(0)
    pilot_rows_list = []
    for fam in sorted(QUERY_FILES):
        r_fam = np.where(tasks == fam)[0]
        k_take = min(20, len(r_fam))
        pilot_rows_list.extend(sorted(rng.choice(r_fam, size=k_take, replace=False).tolist()))
    pilot_rows = np.array(pilot_rows_list, dtype=np.int32)
    all_rows = np.arange(len(qids), dtype=np.int32)

    stage1_records = []
    regime_cache = {}
    for rname, tids, tdocs, tfams, web_share in regimes:
        print(f"\n[2/4] Evaluating {rname} (n_tools={len(tids)}, web_share={web_share:.1%})...")
        idx, raw = retrieve_top100_tfidf(tdocs, qtexts, top_k=100)
        norm = minmax_per_row(raw)
        pred_fam = oof_family_predict(tdocs, tfams, EXT / f"_oof_fam_{rname}.npy")
        oof_acc = float((pred_fam == tfams).mean())
        print(f"      5-fold OOF family classifier accuracy: {oof_acc:.4f}")

        fam_oof = (pred_fam[idx] == tasks[:, None]).astype(np.float32)
        fam_ora = (tfams[idx] == tasks[:, None]).astype(np.float32)

        s_base = raw
        s_fam_oof = norm + 1.0 * fam_oof
        s_fam_ora = norm + 1.0 * fam_ora

        for lname, smat in [("0_base_tfidf", s_base), ("1a_family_oof", s_fam_oof), ("1b_family_oracle", s_fam_ora)]:
            ord_m = np.argsort(-smat, axis=1)
            m_all = eval_metrics(ord_m, all_rows, idx, tids, qids, gold, tfams, tasks)
            stage1_records.append({
                "regime": rname,
                "n_tools": len(tids),
                "web_share": web_share,
                "oof_acc": oof_acc,
                "scope": "all_1252",
                "layer": lname,
                **m_all,
            })
        regime_cache[rname] = (tids, tdocs, tfams, idx, raw, norm, s_fam_oof)

    # Optional Stage 2 LLM Functional Slot Pilot on the 120 stratified queries (Top-10 post-family)
    slot_records = []
    if args.run_slot_pilot:
        print(f"\n[3/4] Running Stage 2 LLM Functional Slot Pilot on {len(pilot_rows)} stratified queries (Top-10 post-family)...")
        cfg_all = json.loads(Path(args.config).read_text(encoding="utf-8"))
        cfg = dict(cfg_all[args.provider])
        cfg["model"] = args.model
        cfg["_resolved_key"] = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
        if not cfg["_resolved_key"]:
            raise RuntimeError("Missing API key env OPENCODE_KEY")

        cache_jsonl = EXT / "toolret_slot_scores_glm53flash.jsonl"
        score_map: Dict[Tuple[str, str], Tuple[int, int, int]] = {}
        if cache_jsonl.exists():
            for line in cache_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    o = json.loads(line)
                    if o.get("ok"):
                        score_map[(str(o["qid"]), str(o["tid"]))] = (int(o["a"]), int(o["i"]), int(o["o"]))

        # Collect unique (qid, tid) across both regimes' Top-10 post-family
        pair_docs: Dict[Tuple[str, str], Tuple[str, str]] = {}
        for rname, (tids, tdocs, tfams, idx, raw, norm, s_fam_oof) in regime_cache.items():
            ord_f = np.argsort(-s_fam_oof, axis=1)
            for r in pilot_rows:
                qid = qids[r]
                for pos in range(10):
                    ti = int(idx[r, ord_f[r, pos]])
                    key = (qid, tids[ti])
                    if key not in pair_docs:
                        pair_docs[key] = (qtexts[r], tdocs[ti])

        todo = [k for k in pair_docs if k not in score_map]
        print(f"      Unique pairs across both regimes: total={len(pair_docs)}, cached={len(pair_docs)-len(todo)}, todo={len(todo)}")

        if todo:
            lock = threading.Lock()
            done_cnt, err_cnt = 0, 0
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=args.workers) as ex, cache_jsonl.open("a", encoding="utf-8") as fh:
                futs = {ex.submit(call_slot_llm, cfg, pair_docs[k][0], pair_docs[k][1]): k for k in todo}
                for fut in as_completed(futs):
                    qid, tid = futs[fut]
                    try:
                        a, i_sc, o_sc = fut.result()
                        with lock:
                            fh.write(json.dumps({"qid": qid, "tid": tid, "ok": True, "a": a, "i": i_sc, "o": o_sc}) + "\n")
                            fh.flush()
                            score_map[(qid, tid)] = (a, i_sc, o_sc)
                            done_cnt += 1
                            if done_cnt % 100 == 0 or done_cnt == len(todo):
                                print(f"      progress: {done_cnt}/{len(todo)} ok, {err_cnt} err ({time.time()-t0:.1f}s)", flush=True)
                    except Exception:
                        with lock:
                            err_cnt += 1

        for rname, (tids, tdocs, tfams, idx, raw, norm, s_fam_oof) in regime_cache.items():
            ord_f = np.argsort(-s_fam_oof, axis=1)
            slot_mat = np.zeros_like(norm, dtype=np.float32)
            top10_mask = np.zeros_like(norm, dtype=bool)
            for r in pilot_rows:
                qid = qids[r]
                for pos in range(10):
                    c = int(ord_f[r, pos])
                    top10_mask[r, c] = True
                    sc = score_map.get((qid, tids[int(idx[r, c])]))
                    if sc is not None:
                        a, i_sc, o_sc = sc
                        slot_mat[r, c] = (0.5 * a + 0.3 * i_sc + 0.2 * o_sc) / 2.0

            base_top10 = s_fam_oof + np.where(top10_mask, 1.0, 0.0).astype(np.float32)
            for lname, smat in [
                ("0_base_tfidf", raw),
                ("1_family_oof", s_fam_oof),
                ("2_fam+slot(w=0.2)", base_top10 + 0.2 * slot_mat),
                ("3_fam+slot(w=0.5)", base_top10 + 0.5 * slot_mat),
                ("4_fam+slot(w=1.0)", base_top10 + 1.0 * slot_mat),
            ]:
                ord_m = np.argsort(-smat, axis=1)
                m_p = eval_metrics(ord_m, pilot_rows, idx, tids, qids, gold, tfams, tasks)
                slot_records.append({"regime": rname, "scope": "pilot_120", "layer": lname, **m_p})

    s1_df = pd.DataFrame(stage1_records)
    s1_df.to_csv(EXT / "external_toolret_stage1.csv", index=False, encoding="utf-8-sig")

    md = [
        "# Stage 3：外部效度与候选池边界验证（ToolRet, ACL 2025）",
        "",
        "在独立外部基准 **ToolRet** 的 6 个代码/推理子任务（`n = 1,252` 条 query）上，构造**干净均衡池（Regime A，3,794 工具，0% web）**与**Web 污染池（Regime B，41,086 工具，90.8% web）**对照，验证 SRA-Bench 失败分层结论的边界。",
        "",
        "## 1. 全量 1,252 条：Stage 1 领域先验在不同候选池生态下的贡献对比",
        "",
        "| 候选池环境 | web 占比 | 层级 | R@1 | R@5 | R@10 | ΔR@10 | fail@10 | 失败降幅 | Top-5 同族占比 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rname in ("RegimeA_CleanCode", "RegimeB_WebPolluted"):
        sub = s1_df[s1_df["regime"] == rname]
        b_r10 = float(sub.iloc[0]["R@10"])
        b_f10 = float(sub.iloc[0]["fail@10"])
        for _, r in sub.iterrows():
            fred = (b_f10 - float(r["fail@10"])) / b_f10 if b_f10 > 0 else 0.0
            md.append(
                f"| `{rname}` | {r['web_share']:.1%} | `{r['layer']}` | {r['R@1']:.4f} | {r['R@5']:.4f} | "
                f"**{r['R@10']:.4f}** | {r['R@10']-b_r10:+.4f} | {r['fail@10']:.1%} | {fred:.1%} | {r['top5_same_fam']:.1%} |"
            )

    if slot_records:
        sl_df = pd.DataFrame(slot_records)
        sl_df.to_csv(EXT / "external_toolret_stage2_slot.csv", index=False, encoding="utf-8-sig")
        md += [
            "",
            "## 2. 分层 120 条 Pilot：Stage 1（领域先验）vs Stage 2（LLM 功能槽重排）净增量对比",
            "",
            "| 候选池环境 | 层级 | R@1 | ΔR@1 (vs fam) | R@5 | ΔR@5 (vs fam) | R@10 | MRR@10 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for rname in ("RegimeA_CleanCode", "RegimeB_WebPolluted"):
            sub = sl_df[sl_df["regime"] == rname]
            f_row = sub[sub["layer"] == "1_family_oof"].iloc[0]
            for _, r in sub.iterrows():
                md.append(
                    f"| `{rname}` | `{r['layer']}` | **{r['R@1']:.4f}** | {r['R@1']-f_row['R@1']:+.4f} | "
                    f"**{r['R@5']:.4f}** | {r['R@5']-f_row['R@5']:+.4f} | {r['R@10']:.4f} | {r['MRR@10']:.4f} |"
                )

    out_md = EXT / "external_toolret_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"\nSaved: {out_md}")


if __name__ == "__main__":
    main()
