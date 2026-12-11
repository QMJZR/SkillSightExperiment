#!/usr/bin/env python
"""P3-1: Full 5,400 SRA-Bench O(1) Query-Side Functional Requirement Profile Expansion.

Reuses existing caches from Val-200 (`val200_query_profiles_glm53flash.jsonl`) and
Holdout-600 (`holdout600_query_profiles_glm53flash.jsonl`), predicts the remaining
~4,600 queries via `glm-5.3-flash` (1 call/query, Head+Tail truncation, resumable),
and saves all 5,400 profiles to `sra5400_query_profiles_glm53flash.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict

import numpy as np

from rerank import load_instances
from val_query_profile_o1 import AUD, BASE, LBL, SR, call_profile_llm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out-jsonl", default=str(AUD / "sra5400_query_profiles_glm53flash.jsonl"))
    args = ap.parse_args()

    _, qtext = load_instances(SR)
    d = np.load(LBL / "dense_top100_8k.npz", allow_pickle=True)
    all_qids = [str(q) for q in d["query_ids"]]

    out_path = Path(args.out_jsonl)
    prof_map: Dict[str, dict] = {}

    # Seed from existing val200 + holdout600 caches and any partial full cache
    seed_files = [
        AUD / "val200_query_profiles_glm53flash.jsonl",
        AUD / "holdout600_query_profiles_glm53flash.jsonl",
        out_path,
    ]
    for sf in seed_files:
        if sf.exists():
            for ln in sf.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    o = json.loads(ln)
                    if o.get("ok") and isinstance(o.get("profile"), dict):
                        prof_map[str(o["query_id"])] = o["profile"]

    # Ensure consolidated out_path has all seeded entries cleanly written once
    if not out_path.exists() and prof_map:
        with out_path.open("w", encoding="utf-8") as fh:
            for qid, prof in sorted(prof_map.items()):
                fh.write(json.dumps({"query_id": qid, "ok": True, "profile": prof}, ensure_ascii=False) + "\n")

    todo = [q for q in all_qids if q not in prof_map]
    print(f"SRA-Bench 5,400 O(1) profiles: total={len(all_qids)}, cached={len(all_qids)-len(todo)}, todo={len(todo)}", flush=True)
    if not todo:
        print("All 5,400 profiles already cached!", flush=True)
        return

    cfg_all = json.loads((BASE / "llm" / "providers.json").read_text(encoding="utf-8"))
    cfg = dict(cfg_all["glm"])
    cfg["model"] = "glm-5.3-flash"
    cfg["_resolved_key"] = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", ""), "")
    if not cfg["_resolved_key"]:
        raise RuntimeError("Missing OPENCODE_KEY")

    lock = threading.Lock()
    done_c, err_c = 0, 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex, out_path.open("a", encoding="utf-8") as fh:
        futs = {ex.submit(call_profile_llm, cfg, qtext[q]): q for q in todo}
        for fut in as_completed(futs):
            qid = futs[fut]
            try:
                prof = fut.result()
                with lock:
                    fh.write(json.dumps({"query_id": qid, "ok": True, "profile": prof}, ensure_ascii=False) + "\n")
                    fh.flush()
                    prof_map[qid] = prof
                    done_c += 1
                    if done_c % 200 == 0 or done_c == len(todo):
                        rate = done_c / max(time.time() - t0, 1e-3)
                        eta = (len(todo) - done_c) / max(rate, 1e-3)
                        print(
                            f"  progress: {done_c}/{len(todo)} ok, {err_c} err "
                            f"({time.time()-t0:.1f}s, {rate:.1f} q/s, ETA {eta:.0f}s)",
                            flush=True,
                        )
            except Exception as exc:
                with lock:
                    err_c += 1
                    if err_c <= 10:
                        print(f"  ERROR {qid}: {exc}", flush=True)

    print(f"Finished! Total cached profiles: {len(prof_map)}/{len(all_qids)}, errors={err_c}", flush=True)


if __name__ == "__main__":
    main()
