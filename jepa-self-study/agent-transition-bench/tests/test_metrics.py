"""Metric boundary tests: empty sets, zero variance, perfect prediction,
AUC on separable labels, ECE/Brier sanity."""

from __future__ import annotations

import unittest

import numpy as np

from atb import metrics


class TestMetricBoundaries(unittest.TestCase):
    def test_empty_returns_nan(self):
        empty = np.zeros((0, 3))
        self.assertTrue(np.isnan(metrics.cosine_mean(empty, empty)))
        self.assertTrue(np.isnan(metrics.variance_ratio(empty, empty)))
        self.assertTrue(np.isnan(metrics.hit_at_k(empty, empty, np.zeros(0, dtype=int))))
        self.assertTrue(np.isnan(metrics.mse(empty, empty)))

    def test_zero_target_variance_ratio_nan(self):
        target = np.full((10, 3), 1.0)
        pred = np.random.default_rng(0).normal(size=(10, 3))
        self.assertTrue(np.isnan(metrics.variance_ratio(pred, target)))

    def test_perfect_prediction_hit_and_cosine(self):
        rng = np.random.default_rng(7)
        bank = rng.normal(size=(20, 5))
        self.assertEqual(metrics.hit_at_k(bank, bank, np.arange(20), k=5), 1.0)
        self.assertAlmostEqual(metrics.cosine_mean(bank, bank), 1.0, places=6)

    def test_auc_separable(self):
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        labels = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(metrics.auc_roc(scores, labels), 1.0)

    def test_auc_single_class_nan(self):
        self.assertTrue(np.isnan(metrics.auc_roc(np.array([0.5, 0.6]), np.array([1, 1]))))

    def test_brier_perfect(self):
        probs = np.array([1.0, 0.0, 1.0])
        labels = np.array([1, 0, 1])
        self.assertAlmostEqual(metrics.brier_score(probs, labels), 0.0)

    def test_ece_perfectly_calibrated(self):
        # Probabilities equal the binary label: each bin's mean prob equals pos rate.
        probs = np.array([0.0, 0.0, 1.0, 1.0])
        labels = np.array([0, 0, 1, 1])
        ece = metrics.expected_calibration_error(probs, labels, n_bins=5)
        self.assertAlmostEqual(ece["ece"], 0.0, places=6)

    def test_bootstrap_empty_nan(self):
        out = metrics.bootstrap_mean_diff(np.zeros(0), np.zeros(0), None, 100, seed=1)
        self.assertTrue(np.isnan(out["diff"]))

    def test_group_bootstrap_runs(self):
        rng = np.random.default_rng(3)
        a = rng.normal(size=40)
        b = rng.normal(size=40)
        groups = np.array([f"g{i % 8}" for i in range(40)])
        out = metrics.bootstrap_mean_diff(a, b, groups, 200, seed=4)
        self.assertEqual(out["unit"], "group")
        self.assertFalse(np.isnan(out["ci95_low"]))

    def test_spearman_monotonic(self):
        x = np.arange(20, dtype=float)
        y = x * 2 + 0.1
        self.assertAlmostEqual(metrics.spearman(x, y), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
