"""P6 tests: ECF shapes/dtype, analytic-vs-numeric gradient, directional
constant-vs-Gaussian loss, CLI artifacts and required keys."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atb import p6_sigreg as p6


class TestSIGRegCore(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.N, self.D, self.S = 6, 4, 3
        self.Z = self.rng.normal(0, 1, (self.N, self.D))
        self.A = p6.random_projection_matrix(self.rng, self.D, self.S)

    def test_shapes_dtype_finite(self):
        loss, grad = p6.sigreg_loss_and_grad(self.Z, self.A)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(grad.shape, (self.N, self.D))
        self.assertTrue(np.all(np.isfinite(grad)))

        ecf = p6.empirical_ecf(self.Z @ self.A)
        self.assertEqual(ecf.shape, (self.S, len(p6.T_GRID)))
        self.assertTrue(np.iscomplexobj(ecf))

        # Projection columns are unit-norm.
        norms = np.linalg.norm(self.A, axis=0)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-8))

    def test_analytic_matches_numeric_gradient(self):
        loss, analytic = p6.sigreg_loss_and_grad(self.Z, self.A)
        eps = 1e-5
        numeric = np.zeros_like(self.Z)
        for i in range(self.N):
            for d in range(self.D):
                Zp = self.Z.copy()
                Zp[i, d] += eps
                Zm = self.Z.copy()
                Zm[i, d] -= eps
                lp, _ = p6.sigreg_loss_and_grad(Zp, self.A)
                lm, _ = p6.sigreg_loss_and_grad(Zm, self.A)
                numeric[i, d] = (lp - lm) / (2 * eps)
        max_diff = float(np.abs(analytic - numeric).max())
        self.assertLess(max_diff, 1e-6)

    def test_constant_embedding_loss_above_gaussian(self):
        Z_const = np.ones((self.N, self.D))
        loss_const, _ = p6.sigreg_loss_and_grad(Z_const, self.A)

        Z_gauss = self.rng.normal(0, 1, (256, self.D))
        A_g = p6.random_projection_matrix(self.rng, self.D, self.S)
        loss_gauss, _ = p6.sigreg_loss_and_grad(Z_gauss, A_g)

        # Collapsed constant marginal has an ECF far from the Gaussian target;
        # near-standard-Gaussian samples should match much better.
        self.assertGreater(loss_const, loss_gauss + 0.1)


class TestP6CLI(unittest.TestCase):
    def test_cli_writes_json_md_with_required_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = p6.main([
                "--mode", "random", "--seeds", "2", "--steps", "80",
                "--batch", "64", "--n-data", "512", "--s-dim", "4",
                "--actions", "3", "--o-dim", "16", "--z-dim", "6",
                "--hidden", "12", "--projections", "8", "--out-dir", str(out),
            ])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p6_sigreg_*.json"))
            mds = list(out.glob("p6_sigreg_*.md"))
            self.assertEqual(len(jsons), 1)
            self.assertEqual(len(mds), 1)

            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["report_meta"]["synthetic"])
            self.assertFalse(report["config"]["closed_loop"])
            self.assertEqual(report["config"]["experiment_kind"], "synthetic_toy_sigreg")
            self.assertEqual(report["config"]["teacher_forced"], "not_applicable")

            variants = report["aggregate"]
            self.assertEqual(len(variants), 4)
            for block in variants.values():
                for metric in p6.METRIC_KEYS:
                    self.assertIn(metric, block["mean"])
                    self.assertIn("mean", block["mean"][metric])
                    self.assertIn("std", block["mean"][metric])
            self.assertIn("per_seed", report)
            self.assertIn("head_note", report)

            md_text = mds[0].read_text(encoding="utf-8")
            self.assertIn("合成玩具实验", md_text)

    def test_held_out_report_carries_boundary_note(self):
        report = p6.run_p6(
            mode="held_out_action", seeds=1, seed_base=1, steps=60, batch=64,
            n_data=512, s_dim=4, a_dim=3, o_dim=16, z_dim=6, hidden=12,
            n_proj=8, use_head=True, lr=1e-3, ema_tau=0.996, sigreg_w=1.0,
            var_w=25.0, cov_w=1.0, gamma=1.0, grad_clip=1.0,
        )
        self.assertTrue(report["boundary_note"])
        self.assertFalse(report["config"]["closed_loop"])


if __name__ == "__main__":
    unittest.main()
