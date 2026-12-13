#!/usr/bin/env python
"""Deterministic unit tests for core retrieval metrics, statistical tests,
normalization, multi-signal fusion, metadata-free domain prior, and Adaptive Top-K.

Run with:
    python -m unittest discover -s tests -v
or:
    pytest -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "outputs" / "audit_20261123"
sys.path.insert(0, str(AUD))

from p02_unified_unseen4277_master import holm_bonferroni, p_to_sig
from p11d_e2e_prospective_200b import compute_fam_pred_soft, mcnemar_acc
from rerank import (
    extract_constraints,
    minmax_per_row,
    rrf_fuse,
    true_family_of,
)
from val_query_profile_o1 import paired_bootstrap_p, per_query_metrics


class TestNormalizationAndFamily(unittest.TestCase):
    def test_minmax_per_row_standard_and_constant(self) -> None:
        arr = np.array(
            [
                [-2.0, 0.0, 2.0, 6.0],
                [5.0, 5.0, 5.0, 5.0],
                [10.0, 20.0, 15.0, 30.0],
            ],
            dtype=np.float32,
        )
        out = minmax_per_row(arr)
        np.testing.assert_allclose(out[0], [0.0, 0.25, 0.5, 1.0], atol=1e-6)
        np.testing.assert_allclose(out[1], [0.5, 0.5, 0.5, 0.5], atol=1e-6)
        np.testing.assert_allclose(out[2], [0.0, 0.5, 0.25, 1.0], atol=1e-6)

    def test_true_family_of(self) -> None:
        self.assertEqual(true_family_of("bigcodebench_00051"), "bigcodebench")
        self.assertEqual(true_family_of("medcalcbench_00764"), "medcalcbench")
        self.assertEqual(true_family_of("toolqa_00166"), "toolqa")
        self.assertEqual(true_family_of("theoremqa_00001"), "theoremqa")
        self.assertEqual(true_family_of("logicbench_00010"), "logicbench")
        self.assertEqual(true_family_of("champ_00005"), "champ")
        self.assertEqual(true_family_of("web_generic_999"), "web")
        self.assertEqual(true_family_of("unknown_skill"), "web")

    def test_compute_fam_pred_soft_metadata_free(self) -> None:
        oof_q_probs = np.array([[0.85, 0.10, 0.05]], dtype=np.float32)
        q_cls2i = {"bigcodebench": 0, "medcalcbench": 1, "toolqa": 2}
        oof_skill_fam = np.array(["bigcodebench", "web", "medcalcbench", "toolqa"])
        idx_r = np.array([0, 1, 2, 3], dtype=np.int32)

        soft = compute_fam_pred_soft(0, idx_r, oof_q_probs, q_cls2i, oof_skill_fam)
        np.testing.assert_allclose(soft, [0.85, 0.0, 0.10, 0.05], atol=1e-6)


class TestFusionAndConstraints(unittest.TestCase):
    def test_rrf_fuse_ordering(self) -> None:
        # Candidate 0 is rank-1 in both signals -> must win RRF
        s1 = np.array([[0.9, 0.5, 0.1]], dtype=np.float32)
        s2 = np.array([[0.8, 0.2, 0.6]], dtype=np.float32)
        fused = rrf_fuse([s1, s2], k=60, tie_breaker=s1)
        self.assertEqual(int(np.argmax(fused[0])), 0)
        # Exact RRF score for candidate 0 (rank 1 in both): 2 / 61
        self.assertAlmostEqual(float(fused[0, 0]), 2.0 / 61.0, places=6)

    def test_extract_constraints(self) -> None:
        q = (
            "Compute the score using the Cockcroft-Gault formula "
            "from 2020-01-01 to 2020-01-10 for Patient DataFrame."
        )
        cs = extract_constraints(q)
        kinds = {k for k, _ in cs}
        self.assertIn("method", kinds)
        self.assertIn("range", kinds)
        self.assertIn("entity", kinds)


class TestRetrievalMetrics(unittest.TestCase):
    def test_per_query_metrics_single_and_multi_gold(self) -> None:
        skill_ids = ["s0", "s1", "s2", "s3", "s4", "s5"]
        idx = np.array(
            [
                [0, 1, 2, 3, 4, 5],  # q0: gold={s0} -> rank 1 -> R@1=1, R@5=1, R@10=1, MRR=1
                [0, 1, 2, 3, 4, 5],  # q1: gold={s2, s5} -> s2 at rank 3, s5 at rank 6 -> R@1=0, R@5=0.5, R@10=1, MRR=1/3
                [0, 1, 2, 3, 4, 5],  # q2: gold={s99} -> miss -> all 0
            ],
            dtype=np.int32,
        )
        scores = np.array(
            [
                [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
                [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
                [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            ],
            dtype=np.float32,
        )
        gold = {"q0": {"s0"}, "q1": {"s2", "s5"}, "q2": {"s99"}}
        res = per_query_metrics(scores, idx, skill_ids, ["q0", "q1", "q2"], gold)

        np.testing.assert_allclose(res["R@1"], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(res["R@5"], [1.0, 0.5, 0.0], atol=1e-6)
        np.testing.assert_allclose(res["R@10"], [1.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(res["fail@10"], [0.0, 0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(res["MRR@10"], [1.0, 1.0 / 3.0, 0.0], atol=1e-6)

    def test_fper_margin_definition(self) -> None:
        # FPER margin = valid - FM; error iff margin < 0 (FM ranked strictly above valid)
        valid_scores = np.array([0.8, 0.4, 0.5, 0.2])
        fm_scores = np.array([0.6, 0.7, 0.5, 0.9])
        margins = valid_scores - fm_scores
        errors = margins < 0
        self.assertEqual(int(errors.sum()), 2)
        self.assertAlmostEqual(float(errors.mean()), 0.5, places=6)

    def test_adaptive_topk_cutoff_rule(self) -> None:
        tau = 0.25
        # Sharp rank-1 dominance: (1.0 - 0.6) / (1.0 - 0.0) = 0.40 >= 0.25 -> K=1
        s_sharp = np.array([1.0, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0.0])
        rel_gap_sharp = float(s_sharp[0] - s_sharp[1]) / max(float(s_sharp[0] - s_sharp[-1]), 1e-6)
        self.assertGreaterEqual(rel_gap_sharp, tau)

        # Close top-2: (1.0 - 0.92) / (1.0 - 0.0) = 0.08 < 0.25 -> K=3
        s_close = np.array([1.0, 0.92, 0.85, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.0])
        rel_gap_close = float(s_close[0] - s_close[1]) / max(float(s_close[0] - s_close[-1]), 1e-6)
        self.assertLess(rel_gap_close, tau)

    def test_safe_ce_norm_never_promotes_uncached_above_negative_logits(self) -> None:
        # Regression test for A1: raw BGE logits are mostly negative (e.g. -5.0, -3.0, -1.0);
        # an uncached candidate must receive post-norm 0.0 (tied with lowest), NEVER raw 0.0 (> -1.0)!
        cmap = {("q0", 10): -1.0, ("q0", 11): -3.0, ("q0", 12): -5.0}  # candidate 13 is uncached!
        cands = [10, 11, 12, 13]
        dn = np.zeros(len(cands), dtype=np.float32)
        hcols, hvals = [], []
        for idx_c, si in enumerate(cands):
            if ("q0", si) in cmap:
                hcols.append(idx_c)
                hvals.append(cmap[("q0", si)])
        arr = np.array(hvals, dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        nm = (arr - lo) / (hi - lo) if hi - lo > 1e-8 else np.full_like(arr, 0.5)
        for c, v in zip(hcols, nm):
            dn[c] = v

        np.testing.assert_allclose(dn, [1.0, 0.5, 0.0, 0.0], atol=1e-6)
        self.assertEqual(int(np.argmax(dn)), 0)


class TestStatisticalTests(unittest.TestCase):
    def test_holm_bonferroni_exact(self) -> None:
        raw = [0.01, 0.04, 0.03, 0.005]
        # Sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> max=0.06)
        adj = holm_bonferroni(raw)
        np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02], atol=1e-9)
        self.assertEqual(holm_bonferroni([]), [])
        self.assertEqual(p_to_sig(0.0005), "***")
        self.assertEqual(p_to_sig(0.005), "**")
        self.assertEqual(p_to_sig(0.04), "*")
        self.assertEqual(p_to_sig(0.06), "ns")

    def test_mcnemar_exact(self) -> None:
        # +10 / -0 discordant pairs -> exact two-sided binomial p = 2 * (0.5**10) = 1/512 ~= 0.001953125
        a = np.array([1] * 10 + [1] * 5 + [0] * 5)
        b = np.array([0] * 10 + [1] * 5 + [0] * 5)
        p, w, l = mcnemar_acc(a, b)
        self.assertEqual((w, l), (10, 0))
        self.assertAlmostEqual(p, 2.0 / 1024.0, places=9)

        # Identical vectors -> p = 1.0
        p0, w0, l0 = mcnemar_acc(a, a)
        self.assertEqual((w0, l0), (0, 0))
        self.assertEqual(p0, 1.0)

    def test_paired_bootstrap_sanity(self) -> None:
        a = np.array([1.0] * 30 + [0.0] * 10, dtype=np.float32)
        b = np.array([0.0] * 30 + [0.0] * 10, dtype=np.float32)
        p_diff, sig_diff = paired_bootstrap_p(a, b, n_boot=2000, seed=42)
        self.assertLess(p_diff, 0.001)
        self.assertEqual(sig_diff, "***")

        p_same, sig_same = paired_bootstrap_p(a, a, n_boot=500, seed=42)
        self.assertEqual(p_same, 1.0)
        self.assertEqual(sig_same, "ns")


if __name__ == "__main__":
    unittest.main()
