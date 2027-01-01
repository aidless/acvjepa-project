"""P9b tests: P9 stream compatibility, MLP gradients, prequential TTT,
paired improvement over Ridge-TTT, and CLI artifacts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atb import p9_ttt_shift as p9
from atb import p9b_neural_ttt as p9b


def _cfg(**over) -> dict:
    base = dict(
        dim=4, n_actions=3, source_envs=2, source_n=40, source_eval_n=20,
        source_var=0.12, shift=0.6, trajectories=5, horizon=6, warmup=4,
        eval_trajectories=2, ridge_alpha=1.0, noise=0.05, bootstrap=30,
        block_size=5, rollout_horizon=2,
    )
    base.update(over)
    return base


def _mlp_cfg(**over) -> dict:
    base = _cfg()
    base.update(dict(
        mlp_hidden=8, mlp_source_steps=60, mlp_batch=16, mlp_lr=0.02,
        mlp_ttt_lr=0.01, grad_clip=5.0, mlp_oracle_steps=60,
    ))
    base.update(over)
    return base


def _run_kwargs(**over) -> dict:
    base = dict(
        seeds=1, seed_base=42, dim=4, n_actions=3, source_envs=2,
        source_n=40, source_var=0.12, shift=0.6, trajectories=5,
        horizon=6, warmup=4, eval_trajectories=2, ridge_alpha=1.0,
        noise=0.05, bootstrap=30, block_size=5, mlp_hidden=8,
        mlp_source_steps=60, mlp_batch=16, mlp_lr=0.02,
        mlp_ttt_lr=0.01, grad_clip=5.0, mlp_oracle_steps=60,
    )
    base.update(over)
    return base


class TestP9bData(unittest.TestCase):
    def test_stream_matches_p9_generator(self):
        seed = 42
        cfg9 = _cfg()
        cfg9b = _mlp_cfg()
        r9 = p9.run_seed(seed, cfg9)
        r9b = p9b.run_seed(seed, cfg9b)
        self.assertAlmostEqual(
            r9b["one_step"]["ridge_frozen"]["mse"],
            r9["one_step"]["source_frozen"]["mse"],
            places=12,
        )
        # P9 reports TTT tail only; P9b reports both full and tail.
        self.assertAlmostEqual(
            r9b["one_step"]["ridge_ttt"]["mse_tail"],
            r9["one_step"]["ttt_online"]["mse"],
            places=12,
        )
        self.assertAlmostEqual(
            r9b["one_step"]["ridge_oracle"]["mse"],
            r9["one_step"]["oracle_target"]["mse"],
            places=12,
        )

    def test_mlp_forward_shapes(self):
        rng = np.random.default_rng(0)
        p = p9b.init_mlp(rng, 5, 7, 3)
        x = rng.normal(size=(4, 5))
        y, h = p9b.mlp_forward(p, x)
        self.assertEqual(y.shape, (4, 3))
        self.assertEqual(h.shape, (4, 7))
        self.assertTrue(np.all(np.isfinite(y)))


class TestP9bMLP(unittest.TestCase):
    def test_gradients_match_finite_difference(self):
        rng = np.random.default_rng(1)
        p = p9b.init_mlp(rng, 4, 6, 3)
        x = rng.normal(0.0, 0.5, size=(5, 4))
        y = rng.normal(0.0, 0.5, size=(5, 3))
        grads, loss = p9b.mlp_grads(p, x, y)
        eps = 1e-6

        def loss_of(params):
            pred, _ = p9b.mlp_forward(params, x)
            return float(np.mean((pred - y) ** 2))

        for key in ("W1", "b1", "W2", "b2"):
            flat = p[key].reshape(-1)
            for idx in range(min(3, flat.size)):
                plus = {k: v.copy() for k, v in p.items()}
                minus = {k: v.copy() for k, v in p.items()}
                plus[key].reshape(-1)[idx] += eps
                minus[key].reshape(-1)[idx] -= eps
                num = (loss_of(plus) - loss_of(minus)) / (2 * eps)
                ana = float(grads[key].reshape(-1)[idx])
                self.assertAlmostEqual(num, ana, delta=2e-5, msg=f"{key}[{idx}]")
        self.assertAlmostEqual(loss, loss_of(p), places=12)

    def test_prequential_predicts_before_update(self):
        rng = np.random.default_rng(2)
        p = p9b.init_mlp(rng, 4, 6, 3)
        x = rng.normal(size=(2, 4))
        y = rng.normal(size=(2, 3))
        frozen, _ = p9b.mlp_forward(p, x)
        pred, err, final = p9b.mlp_prequential(p, x, y, lr=0.05, clip=10.0)
        # First prediction is made with the unadapted source parameters.
        self.assertTrue(np.allclose(pred[0], frozen[0]))
        self.assertAlmostEqual(err[0], float(np.mean((frozen[0] - y[0]) ** 2)),
                               places=12)
        # The second prediction uses parameters after one update on row 0.
        self.assertFalse(np.allclose(pred[1], frozen[1]))
        self.assertFalse(np.allclose(final["W1"], p["W1"]))

    def test_deterministic_given_seed(self):
        r1 = p9b.run_seed(7, _mlp_cfg())
        r2 = p9b.run_seed(7, _mlp_cfg())
        for method in p9b.METHODS:
            self.assertEqual(r1["one_step"][method]["mse"],
                             r2["one_step"][method]["mse"])
        for key in p9b.PAIR_KEYS:
            self.assertEqual(r1["paired"][key]["diff"], r2["paired"][key]["diff"])

    def test_mlp_ttt_beats_frozen_on_shifted_stream(self):
        rep = p9b.run_seed(42, _mlp_cfg())
        self.assertLess(rep["one_step"]["mlp_ttt"]["mse_tail"],
                        rep["one_step"]["mlp_frozen"]["mse_tail"])
        self.assertLess(rep["paired"]["mlp_ttt_minus_mlp_frozen"]["ci95_high"], 0)


class TestP9bReport(unittest.TestCase):
    def test_run_p9b_aggregates(self):
        rep = p9b.run_p9b(seeds=2, seed_base=1, **{
            k: v for k, v in _run_kwargs().items() if k not in ("seeds", "seed_base")
        })
        agg = rep["aggregate"]
        for method in p9b.METHODS:
            self.assertIn("mean", agg["one_step"][method]["mse_tail"])
        for key in p9b.PAIR_KEYS:
            self.assertIn("diff", agg["paired"][key])
            self.assertEqual(agg["paired"][key]["n_seeds"], 2)
        self.assertEqual(len(agg["adaptation_curve_mlp"]["mean"]), 6)
        self.assertIn("auroc", agg["ood"]["mlp"])
        self.assertFalse(rep["config"]["closed_loop"])
        self.assertEqual(rep["config"]["experiment_kind"],
                         "synthetic_dynamics_shift_neural_ttt_ood")
        md = p9b._render_md(rep)
        self.assertIn("P9b", md)
        self.assertIn("mlp_ttt_minus_ridge_ttt", md)

    def test_control_boundary_note(self):
        rep = p9b.run_p9b(seeds=1, seed_base=1, **{
            k: v for k, v in _run_kwargs(shift=0.12).items()
            if k not in ("seeds", "seed_base")
        })
        self.assertIn("In-distribution control", rep["boundary_note"])

    def test_cli_writes_json_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = p9b.main([
                "--seeds", "1", "--dim", "4", "--actions", "3",
                "--source-envs", "2", "--source-n", "40",
                "--trajectories", "5", "--horizon", "6", "--warmup", "4",
                "--eval-trajectories", "2", "--bootstrap", "20",
                "--block-size", "5", "--mlp-hidden", "8",
                "--mlp-source-steps", "60", "--mlp-oracle-steps", "60",
                "--mlp-batch", "16", "--out-dir", str(out),
            ])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p9b_neural_ttt_shift0.6_*.json"))
            mds = list(out.glob("p9b_neural_ttt_shift0.6_*.md"))
            self.assertEqual(len(jsons), 1)
            self.assertEqual(len(mds), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["report_meta"]["synthetic"])
            self.assertFalse(report["config"]["closed_loop"])
            self.assertEqual(report["config"]["experiment_kind"],
                             "synthetic_dynamics_shift_neural_ttt_ood")
            self.assertIn("合成玩具实验", mds[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
