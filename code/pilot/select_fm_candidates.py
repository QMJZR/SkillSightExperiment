#!/usr/bin/env python
"""Merge LLM pre-labels and pick high-recall FM candidates for human audit.

Rule (same as the pilot):
  any provider semantic == 2
  and all providers judge functional_status == invalid
  and at least one provider says invalid_reason == topic_related

Outputs an xlsx with one row per candidate, plus a CSV for analysis.
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

PROVIDERS = ["deepseek", "zhipu", "qwen", "openai"]


def load_provider(path: str) -> pd.DataFrame:
    rows = []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        p = rec.get("parsed") or {}
        rows.append({
            "pair_id": rec["pair_id"],
            "semantic": p.get("semantic"),
            "coverage": p.get("coverage"),
            "functional_status": "valid" if p.get("functional_equivalent") else "invalid",
            "invalid_reason": p.get("invalid_reason", ""),
            "confidence": p.get("confidence"),
            "error": rec.get("error"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-dir", required=True, help="dir containing {provider}.jsonl")
    ap.add_argument("--blind", required=True, help="annotation_*.csv with query/skill text")
    ap.add_argument("--key", required=True, help="annotation_*_key.csv with rank, gold")
    ap.add_argument("--out", required=True, help="output xlsx path")
    ap.add_argument("--providers", default="deepseek,zhipu")
    args = ap.parse_args()

    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    frames = {}
    for p in providers:
        path = os.path.join(args.llm_dir, f"{p}.jsonl")
        if not os.path.exists(path):
            print(f"[warn] missing {path}")
            continue
        frames[p] = load_provider(path).set_index("pair_id")
        print(f"[{p}] rows={len(frames[p])}")

    if not frames:
        raise SystemExit("no provider outputs found")

    blind = pd.read_csv(args.blind)
    blind["pair_id"] = blind["pair_id"].astype(str)
    key = pd.read_csv(args.key)
    key["pair_id"] = key["pair_id"].astype(str)

    df = blind.merge(key[["pair_id", "query_id", "task", "skill_id", "rank_dense", "score_dense", "is_gold"]],
                     on="pair_id", how="left")

    any_sem2 = pd.Series(False, index=df.index)
    all_invalid = pd.Series(True, index=df.index)
    any_topic = pd.Series(False, index=df.index)
    per_model = {}

    for p, frame in frames.items():
        aligned = frame.reindex(df["pair_id"].tolist()).reset_index(drop=True)
        sem = aligned["semantic"].fillna(-1)
        fs = aligned["functional_status"].fillna("invalid")
        ir = aligned["invalid_reason"].fillna("")
        per_model[p] = aligned
        any_sem2 |= (sem == 2)
        all_invalid &= (fs == "invalid")
        any_topic |= ((sem == 2) & (ir == "topic_related"))

    df["n_models"] = len(frames)
    df["any_sem2"] = any_sem2
    df["all_invalid"] = all_invalid
    df["any_topic_related"] = any_topic
    df["is_fm_candidate"] = any_sem2 & all_invalid & any_topic

    for p, aligned in per_model.items():
        df[f"{p}_sem"] = aligned["semantic"].to_numpy()
        df[f"{p}_status"] = aligned["functional_status"].to_numpy()
        df[f"{p}_reason"] = aligned["invalid_reason"].to_numpy()

    cand = df[df["is_fm_candidate"]].copy()
    cand["priority"] = "sample30"
    cand.loc[cand["rank_dense"] <= 2, "priority"] = "rank12"
    cand = cand.sort_values(["priority", "rank_dense", "pair_id"])

    out_cols = ["pair_id", "query_id", "task", "rank_dense", "is_gold", "skill_name", "query",
                "skill_description", "skill_snippet", "priority"]
    for p in per_model:
        out_cols += [f"{p}_sem", f"{p}_status", f"{p}_reason"]
    out_cols += ["human_status", "human_sem", "missing_type", "fm", "notes"]
    for c in out_cols:
        if c not in cand.columns:
            cand[c] = ""
    out = cand[out_cols]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_excel(args.out, index=False)
    csv_path = os.path.splitext(args.out)[0] + ".csv"
    out.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print()
    print(f"pairs={len(df)}  candidates={len(cand)}  ({len(cand)/len(df):.1%})")
    print(cand["priority"].value_counts().to_string())
    print()
    print("by task:")
    print(cand.groupby("task").size().to_string())
    print()
    print(f"wrote {args.out}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
