#!/usr/bin/env python
"""Stage 2 — Route B: Lightweight LLM Structured Functional Slot Matching Pilot.

Evaluates whether scoring (query, candidate_skill) pairs on three explicit functional slots
    1. action          (core computation / formula / API / method)
    2. input_source    (required data source / domain entities / granularity)
    3. output_contract (output type / format / explicit constraints)
improves post-family-prior reranking on the 200-query validation split across all 6 tasks,
especially on non-code tasks (toolqa, theoremqa, medcalcbench, logicbench, champ).

Strictly leak-free: the LLM sees ONLY `query` and `skill (name + description + snippet)`.
Uses OpenCode Go `glm-5.3-flash` with concurrent workers and resume by `query_id::skill_id`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

BASE = Path(r"C:\Users\22644\Desktop\NLP学习\实验推进")
AUD = BASE / "outputs" / "audit_20261123"
LBL = BASE / "标注"
SR = Path(
    r"C:\Users\22644\Desktop\NLP学习\agent\skill\Skill Retrieval + SkillSight\复现实验\SkillSight复现\third_party\SR-Agents-main"
)
TASKS = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ", "bigcodebench"]

SYSTEM_PROMPT = (
    "You are a strict functional compatibility evaluator for LLM agent skills.\n"
    "Given a user task query and a candidate skill description/snippet, score functional "
    "compatibility on three independent slots (each an integer 0, 1, or 2):\n"
    "- action: Does the skill provide the EXACT core computation, formula, algorithm, API, "
    "or reasoning method needed? (2=exact/complete, 1=partially related, 0=wrong method or generic advice)\n"
    "- input_source: Does the skill match the required data source, tool/DB, domain entities, "
    "or input granularity? (2=exact match or not applicable, 1=partial, 0=wrong data source/domain)\n"
    "- output_contract: Does the skill satisfy the required output type, format, or explicit "
    "constraints? (2=matches, 1=partial/unspecified, 0=incompatible)\n"
    'Return ONLY a compact JSON object: {"action": 0|1|2, "input_source": 0|1|2, "output_contract": 0|1|2}. '
    "No markdown fences or explanation."
)


def minmax_per_row(arr: np.ndarray) -> np.ndarray:
    lo = arr.min(axis=1, keepdims=True)
    hi = arr.max(axis=1, keepdims=True)
    denom = hi - lo
    return np.where(denom > 1e-8, (arr - lo) / np.where(denom > 1e-8, denom, 1.0), 0.5).astype(np.float32)


def load_provider_cfg(config_path: Path, provider: str, model_override: str) -> dict:
    cfg_all = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = dict(cfg_all[provider])
    if model_override:
        cfg["model"] = model_override
    api_key = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
    if not api_key:
        raise RuntimeError(f"Missing API key for provider '{provider}'")
    cfg["_resolved_key"] = api_key
    return cfg


def parse_slots(text: str) -> Tuple[int, int, int]:
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    s, e = raw.find("{"), raw.rfind("}")
    if s == -1 or e <= s:
        raise ValueError(f"No JSON object in: {raw[:120]}")
    obj = json.loads(raw[s : e + 1])
    a = int(obj["action"])
    inp = int(obj["input_source"])
    out = int(obj["output_contract"])
    for v in (a, inp, out):
        if v not in (0, 1, 2):
            raise ValueError(f"Out of range slot value: {obj}")
    return a, inp, out


def call_slot_llm(cfg: dict, query: str, skill: dict) -> Tuple[int, int, int]:
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {cfg['_resolved_key']}",
        "Content-Type": "application/json",
    }
    headers.update(cfg.get("headers") or {})
    user_msg = (
        f"[QUERY]\n{query[:1400]}\n\n"
        f"[SKILL]\nName: {str(skill.get('name', ''))[:200]}\n"
        f"Description: {str(skill.get('description', ''))[:400]}\n"
        f"Content:\n{str(skill.get('content', ''))[:1400]}"
    )
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 200,
    }
    if cfg.get("extra_body"):
        payload.update(cfg["extra_body"])

    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content") or ""
            if not content.strip():
                raise ValueError("Empty content")
            return parse_slots(content)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(BASE / "llm" / "providers.json"))
    ap.add_argument("--provider", default="glm")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--top-m", type=int, default=15, help="Post-family-prior Top-M candidates to score per val query")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-jsonl", default=str(AUD / "val_slot_scores_glm53flash.jsonl"))
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    print("[1/4] Loading corpus, instances, Dense Top-100, and OOF families...")
    with zipfile.ZipFile(SR / "data" / "bench" / "corpus" / "corpus.json.zip") as zf:
        with zf.open("corpus.json") as fh:
            corpus = json.load(fh)
    skill_ids = [str(s["skill_id"]) for s in corpus]
    sid2idx = {s: i for i, s in enumerate(skill_ids)}

    gold: Dict[str, Set[str]] = {}
    qtext: Dict[str, str] = {}
    for t in TASKS:
        inst = json.loads((SR / "data" / "bench" / "instances" / f"{t}.json").read_text(encoding="utf-8"))
        for x in inst:
            qid = str(x["instance_id"])
            gold[qid] = {str(g) for g in x.get("skill_annotations", [])}
            qtext[qid] = str(x.get("question", ""))

    ps = pd.read_csv(LBL / "pilot_sample.csv")
    ps["query_id"] = ps["query_id"].astype(str)
    val_qids = set(ps[ps["split"] == "validation"]["query_id"])

    d = np.load(LBL / "dense_top100_8k.npz", allow_pickle=True)
    qids_all = [str(q) for q in d["query_ids"]]
    tasks_all = np.array([str(t) for t in d["tasks"]])
    val_rows = np.array([i for i, q in enumerate(qids_all) if q in val_qids], dtype=np.int32)

    qids = [qids_all[r] for r in val_rows]
    tasks = tasks_all[val_rows]
    idx = d["indices"][val_rows].astype(np.int32)
    raw = d["scores"][val_rows].astype(np.float32)
    norm = minmax_per_row(raw)

    oof_fam = np.load(AUD / "_oof_pred_families_5fold.npy", allow_pickle=True).astype(str)
    fam_match = (oof_fam[idx] == tasks[:, None]).astype(np.float32)
    fam_score = norm + 1.0 * fam_match
    fam_order = np.argsort(-fam_score, axis=1)

    # Collect target pairs: Top-M after Dense + family_oof
    target_pairs: List[Tuple[str, str]] = []
    seen_pairs = set()
    for r, qid in enumerate(qids):
        for pos in range(min(args.top_m, idx.shape[1])):
            si = int(idx[r, fam_order[r, pos]])
            sid = skill_ids[si]
            key = (qid, sid)
            if key not in seen_pairs:
                seen_pairs.add(key)
                target_pairs.append(key)

    # Load cache
    out_path = Path(args.out_jsonl)
    score_map: Dict[Tuple[str, str], Tuple[int, int, int]] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("ok"):
                score_map[(str(obj["query_id"]), str(obj["skill_id"]))] = (
                    int(obj["action"]),
                    int(obj["input_source"]),
                    int(obj["output_contract"]),
                )

    todo = [p for p in target_pairs if p not in score_map]
    print(f"[2/4] Validation pairs (top-{args.top_m} post-family): total={len(target_pairs)}, cached={len(target_pairs)-len(todo)}, todo={len(todo)}")

    if not args.eval_only and todo:
        cfg = load_provider_cfg(Path(args.config), args.provider, args.model)
        print(f"      Calling {cfg['model']} with {args.workers} workers...")
        lock = threading.Lock()
        done_cnt = 0
        err_cnt = 0
        t0 = time.time()

        def work(pair: Tuple[str, str]):
            qid, sid = pair
            a, inp, out = call_slot_llm(cfg, qtext[qid], corpus[sid2idx[sid]])
            return qid, sid, a, inp, out

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex, out_path.open("a", encoding="utf-8") as fh:
            futs = {ex.submit(work, p): p for p in todo}
            for fut in as_completed(futs):
                qid, sid = futs[fut]
                try:
                    _, _, a, inp, out = fut.result()
                    rec = {
                        "query_id": qid,
                        "skill_id": sid,
                        "ok": True,
                        "action": a,
                        "input_source": inp,
                        "output_contract": out,
                        "model": cfg["model"],
                    }
                    with lock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        score_map[(qid, sid)] = (a, inp, out)
                        done_cnt += 1
                        if done_cnt % 100 == 0 or done_cnt == len(todo):
                            print(f"      progress: {done_cnt}/{len(todo)} ok, {err_cnt} err ({time.time()-t0:.1f}s)", flush=True)
                except Exception as exc:
                    with lock:
                        err_cnt += 1
                        if err_cnt <= 10:
                            print(f"      ERROR {qid}::{sid}: {exc}", flush=True)

    print("[3/4] Evaluating Gold vs Validation FM separation across all tasks...")
    # Build slot matrices on Dense Top-100 (0 for unscored ranks > top_m, which stay below top_m anyway)
    slot_w = np.zeros_like(norm, dtype=np.float32)
    slot_eq = np.zeros_like(norm, dtype=np.float32)
    slot_act = np.zeros_like(norm, dtype=np.float32)
    for r, qid in enumerate(qids):
        for c in range(idx.shape[1]):
            sid = skill_ids[int(idx[r, c])]
            sc = score_map.get((qid, sid))
            if sc is not None:
                a, inp, out = sc
                slot_w[r, c] = (0.5 * a + 0.3 * inp + 0.2 * out) / 2.0
                slot_eq[r, c] = (a + inp + out) / 6.0
                slot_act[r, c] = a / 2.0

    # Gold vs confirmed FM AUROC on scored pairs
    corr = pd.read_csv(AUD / "human_labels_corrected.csv")
    vkey = pd.read_csv(LBL / "annotation_validation_key.csv")
    vkey["pair_id"] = vkey["pair_id"].astype(str)
    v2sid = dict(zip(vkey["pair_id"], vkey["skill_id"].astype(str)))
    fm_pairs = set()
    for _, row in corr[corr["fm"].astype(str).str.lower().str.strip() == "yes"].iterrows():
        sid = v2sid.get(str(row["pair_id"]))
        if sid:
            fm_pairs.add((str(row["query_id"]), sid))

    pair_records = []
    for r, qid in enumerate(qids):
        gs = gold.get(qid, set())
        t = tasks[r]
        for pos in range(min(args.top_m, idx.shape[1])):
            sid = skill_ids[int(idx[r, fam_order[r, pos]])]
            sc = score_map.get((qid, sid))
            if sc is None:
                continue
            a, inp, out = sc
            label = "gold" if sid in gs else ("fm" if (qid, sid) in fm_pairs else "other")
            pair_records.append({
                "query_id": qid,
                "skill_id": sid,
                "task": t,
                "label": label,
                "action": a / 2.0,
                "input_source": inp / 2.0,
                "output_contract": out / 2.0,
                "slot_w": (0.5 * a + 0.3 * inp + 0.2 * out) / 2.0,
                "slot_eq": (a + inp + out) / 6.0,
            })
    pdf = pd.DataFrame(pair_records)
    pdf.to_csv(AUD / "val_slot_pairs_eval.csv", index=False, encoding="utf-8-sig")

    auc_rows = []
    for scope_name, sub in [("ALL", pdf), ("non_code_5tasks", pdf[pdf["task"] != "bigcodebench"])] + [
        (t, pdf[pdf["task"] == t]) for t in TASKS
    ]:
        g_sub = sub[sub["label"] == "gold"]
        f_sub = sub[sub["label"] == "fm"]
        if len(g_sub) >= 2 and len(f_sub) >= 2:
            y = np.concatenate([np.ones(len(g_sub)), np.zeros(len(f_sub))])
            s = np.concatenate([g_sub["slot_w"].values, f_sub["slot_w"].values])
            auc_rows.append({
                "scope": scope_name,
                "n_gold": len(g_sub),
                "n_fm": len(f_sub),
                "gold_mean": float(g_sub["slot_w"].mean()),
                "fm_mean": float(f_sub["slot_w"].mean()),
                "auroc_slot_w": float(roc_auc_score(y, s)),
                "auroc_action": float(roc_auc_score(y, np.concatenate([g_sub["action"].values, f_sub["action"].values]))),
            })

    print("[4/4] Evaluating post-family-prior reranking gains on validation 200 queries...")
    def eval_sc(sc_mat: np.ndarray, row_subset: np.ndarray) -> dict:
        order = np.argsort(-sc_mat, axis=1)[:, :10]
        r1s, r5s, r10s, mrrs, h10s = [], [], [], [], []
        for r in row_subset:
            gs = gold.get(qids[r], set())
            if not gs:
                continue
            top = idx[r][order[r]]
            n_g = len(gs)
            r1s.append(len(gs & {skill_ids[top[0]]}) / n_g)
            r5s.append(len(gs & {skill_ids[j] for j in top[:5]}) / n_g)
            r10s.append(len(gs & {skill_ids[j] for j in top[:10]}) / n_g)
            h10s.append(1.0 if (gs & {skill_ids[j] for j in top[:10]}) else 0.0)
            rr = 0.0
            for rank_i, j in enumerate(top, 1):
                if skill_ids[j] in gs:
                    rr = 1.0 / rank_i
                    break
            mrrs.append(rr)
        return {
            "n": int(len(r10s)),
            "R@1": float(np.mean(r1s)),
            "R@5": float(np.mean(r5s)),
            "R@10": float(np.mean(r10s)),
            "MRR@10": float(np.mean(mrrs)),
            "fail@10": float(1.0 - np.mean(h10s)),
        }

    # Keep unscored ranks (> top_m) strictly below top_m by adding slot score only to top_m
    topm_mask = np.zeros_like(norm, dtype=bool)
    for r in range(len(qids)):
        topm_mask[r, fam_order[r, : args.top_m]] = True
    # Base bonus +1.0 for being in top_m post-family so reranking stays cleanly within top_m
    base_topm = fam_score + np.where(topm_mask, 1.0, 0.0).astype(np.float32)

    configs = [
        ("0_dense_base", raw),
        ("1_family_oof", fam_score),
        ("2_fam+slot_w(w=0.1)", base_topm + 0.1 * slot_w),
        ("3_fam+slot_w(w=0.2)", base_topm + 0.2 * slot_w),
        ("4_fam+slot_w(w=0.5)", base_topm + 0.5 * slot_w),
        ("5_fam+slot_w(w=1.0)", base_topm + 1.0 * slot_w),
        ("6_fam+slot_eq(w=0.5)", base_topm + 0.5 * slot_eq),
        ("7_fam+action_only(w=0.5)", base_topm + 0.5 * slot_act),
    ]

    rr_rows = []
    all_idx = np.arange(len(qids))
    noncode_idx = np.where(tasks != "bigcodebench")[0]
    for cname, smat in configs:
        for scope_name, subset in [("ALL_200", all_idx), ("non_code_158", noncode_idx)] + [
            (t, np.where(tasks == t)[0]) for t in TASKS
        ]:
            m = eval_sc(smat, subset)
            rr_rows.append({"scope": scope_name, "variant": cname, **m})

    rr_df = pd.DataFrame(rr_rows)
    rr_df.to_csv(AUD / "val_slot_rerank_pilot.csv", index=False, encoding="utf-8-sig")

    md = [
        f"# Stage 2 路线 B：Validation 200 条 LLM 结构化功能槽匹配 Pilot（Top-{args.top_m}）",
        "",
        f"- 评测范围：`validation` 200 条 query（覆盖全部 6 个任务），对 `Dense + family_oof` 后的 Top-{args.top_m} 候选（共 `{len(target_pairs)}` 对）进行三槽位打分（`action` / `input_source` / `output_contract`），严格零答案泄漏。",
        "",
        "## 1. 全量 200 条与非代码 5 任务（158 条）重排净增益",
        "",
        "| 范围 | 变体 | R@1 | R@5 | R@10 | ΔR@10 (vs fam) | MRR@10 | fail@10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sc in ("ALL_200", "non_code_158"):
        sub = rr_df[rr_df["scope"] == sc]
        fam_r10 = float(sub[sub["variant"] == "1_family_oof"].iloc[0]["R@10"])
        for _, r in sub.iterrows():
            md.append(
                f"| `{sc}` | `{r['variant']}` | **{r['R@1']:.4f}** | **{r['R@5']:.4f}** | "
                f"**{r['R@10']:.4f}** | {float(r['R@10'])-fam_r10:+.4f} | {r['MRR@10']:.4f} | {r['fail@10']:.1%} |"
            )

    md += [
        "",
        "## 2. 分任务对比（`1_family_oof` vs `4_fam+slot_w(w=0.5)`）",
        "",
        "| 任务 | n | R@1 (fam → +slot) | R@5 (fam → +slot) | R@10 (fam → +slot) | MRR@10 (fam → +slot) |",
        "|---|---:|---|---|---|---|",
    ]
    for t in TASKS:
        b = rr_df[(rr_df["scope"] == t) & (rr_df["variant"] == "1_family_oof")].iloc[0]
        a = rr_df[(rr_df["scope"] == t) & (rr_df["variant"] == "4_fam+slot_w(w=0.5)")].iloc[0]
        md.append(
            f"| `{t}` | {int(b['n'])} | {b['R@1']:.3f} → **{a['R@1']:.3f}** ({a['R@1']-b['R@1']:+.3f}) | "
            f"{b['R@5']:.3f} → **{a['R@5']:.3f}** ({a['R@5']-b['R@5']:+.3f}) | "
            f"{b['R@10']:.3f} → **{a['R@10']:.3f}** ({a['R@10']-b['R@10']:+.3f}) | "
            f"{b['MRR@10']:.3f} → **{a['MRR@10']:.3f}** ({a['MRR@10']-b['MRR@10']:+.3f}) |"
        )

    md += [
        "",
        "## 3. Gold vs 人工确认 FM 区分度（AUROC）",
        "",
        "| 范围 | n_gold | n_fm | Gold 槽均分 | FM 槽均分 | AUROC (slot_w) | AUROC (action) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in auc_rows:
        md.append(
            f"| `{row['scope']}` | {row['n_gold']} | {row['n_fm']} | {row['gold_mean']:.3f} | "
            f"{row['fm_mean']:.3f} | **{row['auroc_slot_w']:.3f}** | {row['auroc_action']:.3f} |"
        )

    out_md = AUD / "val_slot_rerank_summary.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"))
    print(f"\nSaved: {out_md}")


if __name__ == "__main__":
    main()
