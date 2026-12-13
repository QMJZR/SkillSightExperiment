#!/usr/bin/env python
"""One-click reproducibility entrypoint for all core experimental tables from cached artifacts.

Runs:
  1. Unit tests (`tests/test_metrics_and_rerank.py`)
  2. P0-1: Bidirectional metadata-free OOF query/skill domain prior (`query_task_classifier_p01.py`)
  3. P0-2: Unified Unseen-4,277 Master Table + Holm-Bonferroni + Val-200 sensitivity (`p02_unified_unseen4277_master.py`)
  4. P0-3: Aligned post-family residual FM recomputation (`p03_fm_post_family_recompute.py`)
  5. P0-4: Expanded 105-query author-verified FPER benchmark (`p04_expanded_fper_eval.py`)
  6. P0-5: HyDE / Query2doc controlled comparison on Holdout-600 (`p05_hyde_query2doc_eval.py`)
  7. P1-2: 3-seed distillation robustness & Gold-supervised upper bound (`p12_eval_multiseed_and_sup.py`)
  8. P1-4: Unified online latency / token / cost / hardware table (`p14_unified_efficiency_table.py`)
  9. P1-1d: Prospective Unseen-200B & Pooled-400 E2E summary from cached runs (`p11d_e2e_prospective_200b.py`)

Usage:
    python scripts/reproduce_main_tables.py [--skip-slow]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "outputs" / "audit_20261123"


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n{'='*72}\n[STEP] {label}\n  CMD: {' '.join(cmd)}\n{'='*72}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    dt = time.time() - t0
    if proc.returncode != 0:
        raise SystemExit(f"[FAIL] {label} exited with code {proc.returncode} after {dt:.1f}s")
    print(f"[OK] {label} finished in {dt:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-slow", action="store_true", help="Skip P0-1/P0-2 if only verifying quick checks")
    args = ap.parse_args()

    py = sys.executable
    ext = ROOT / "outputs" / "external_toolret"
    steps: list[tuple[str, list[str]]] = [
        ("Unit Tests (12 tests: metrics, fusion, Holm, McNemar, AdaptK, safe CE norm)", [py, "-m", "unittest", "discover", "-s", "tests", "-v"]),
        ("P0-3 Aligned Post-Family Residual FM", [py, str(AUD / "p03_fm_post_family_recompute.py")]),
        ("P0-4 Expanded 105-Query Hard-Negative FPER", [py, str(AUD / "p04_expanded_fper_eval.py")]),
        ("P0-5 + C2 HyDE / Query2doc Controlled & Full-26k Comparison", [py, str(AUD / "p05_hyde_query2doc_eval.py")]),
        ("P1-2 3-Seed Distillation & Supervised Upper Bound", [py, str(AUD / "p12_eval_multiseed_and_sup.py")]),
        ("P1-4 Unified Online Efficiency Table", [py, str(AUD / "p14_unified_efficiency_table.py")]),
        ("P8-B3 ToolRet Unified Zero-Metadata & In-Domain Zero-Gold Distillation", [py, str(ext / "p8_eval_toolret_unified.py")]),
        ("P8-B1 Complete 2x2x3 Factorial E2E (from cache)", [py, str(AUD / "p8_e2e_orthogonal_complete.py")]),
    ]
    if not args.skip_slow:
        steps.insert(1, ("P0-1 Metadata-Free OOF Query Task Classifier", [py, str(AUD / "query_task_classifier_p01.py")]))
        steps.insert(2, ("P8-B2 Inductive Classifier & Label-Efficiency Audit", [py, str(AUD / "p8_inductive_and_labeleff.py")]))
        steps.insert(3, ("P0-2 + A1/A2 Unified Unseen-4,277 Master Table", [py, str(AUD / "p02_unified_unseen4277_master.py")]))

    t_all = time.time()
    for label, cmd in steps:
        run_step(label, cmd)
    print(f"\nALL {len(steps)} REPRODUCIBILITY STEPS PASSED in {time.time() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
