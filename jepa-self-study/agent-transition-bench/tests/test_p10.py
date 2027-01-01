"""P10 tests: observation stream, representation training, prequential TTT,
paired comparison, CLI artifacts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atb import p10_rep_ttt as p10
from atb import p5_neural_jepa as p5


def _cfg(**over) -> dict:
    base = dict(
        dim=4, n_actions=3, source_envs=2, source_n=30, source_eval_n=100,
        source_var=0.12, shift=0.6, trajectories=5, horizon=6, warmup=4,
        eval_trajectories=2, ridge_alpha=1.0, noise=0.05, bootstrap=20,
        block_size=5, o_dim=8, obs_noise=0.10, z_dim=4, rep_hidden=8,
        rep_steps=40, rep_batch=16, rep_lr=0.005, ema_tau=0.99,
        rep_ttt_lr=0.01, direct_hidden=8, direct_steps=40, direct_batch=16,
        direct_lr=0.02, direct_ttt_lr=0.01, grad_clip=5.0, decoder_alpha=0.01,
    )
    base.update(over)
    return base


def _run_kwargs(**over) -> dict:
    base = dict(
        seeds=1, seed_base=42, dim=4, n_actions=3, source_envs=2,
        source_n=30, source_var=0.12, shift=0.6, trajectories=5,
        horizon=6, warmup=4, eval_trajectories=2, ridge_alpha=1.0,
        noise=0.05, bootstrap=20, block_size=5, o_dim=8, obs_noise=0.10,
        z_dim=4, rep_hidden=8, rep_steps=40, rep_batch=16, rep_lr=0.005,
        ema_tau=0.99, rep_ttt_lr=0.01, direct_hidden=8, direct_steps=40,
        direct_batch=16, direct_lr=0.02, direct_ttt_lr=0.01,
        grad_clip=5.0, decoder_alpha=0.01,
    )
    base.update(over)
    return base


class TestP10Data(unittest.TestCase):
    def test_observation_shapes_and_ranges(self):
        data = p10.build_observations(7, _cfg())
        n_src = 2 * 30
        self.assertEqual(data["source_train_o0"].shape, (n_src, 8))
        self.assertEqual(data["source_train_o1"].shape, (n_src, 8))
        self.assertEqual(data["source_train_a"].shape, (n_src, 3))
        self.assertEqual(data["source_eval_o0"].shape, (2 * 100, 8))
        self.assertEqual(data["target_o0"].shape, (5 * 6, 8))
        self.assertEqual(data["W_obs"].shape, (4, 8))
        for key in ("source_train_o0", "source_train_o1", "target_o0", "target_o1"):
            self.assertTrue(np.all(np.isfinite(data[key])))
        self.assertTrue(np.allclose(data["source_train_a"].sum(axis=1), 1.0))

    def test_observations_deterministic(self):
        a = p10.build_observations(7, _cfg())
        b = p10.build_observations(7, _cfg())
        self.assertTrue(np.allclose(a["target_o0"], b["target_o0"]))
        self.assertTrue(np.allclose(a["W_obs"], b["W_obs"]))


class TestP10Components(unittest.TestCase):
    def test_representation_training_shapes(self):
        data = p10.build_observations(3, _cfg())
        rep = p10.train_representation(
            data["source_train_o0"], data["source_train_o1"],
            data["source_train_a"], 3, 8, 4, 3, 8, 40, 16, 0.005, 0.99, 5.0,
        )
        self.assertIn("E_W", rep["params"])
        self.assertIn("P_W2", rep["params"])
        self.assertIn("E_W", rep["target"])
        self.assertNotIn("P_W2", rep["target"])
        self.assertTrue(np.isfinite(rep["loss_tail"]))
        self.assertEqual(rep["params"]["E_W"].shape, (8, 4))
        self.assertEqual(rep["params"]["P_W2"].shape, (8, 4))

    def test_decoder_fit_and_decode(self):
        rng = np.random.default_rng(0)
        z = rng.normal(size=(50, 4))
        y = rng.normal(size=(50, 6))
        theta = p10.fit_ridge_decoder(z, y, 0.01)
        self.assertEqual(theta.shape, (5, 6))
        pred = p10.decode(theta, z)
        self.assertEqual(pred.shape, (50, 6))
        self.assertTrue(np.all(np.isfinite(pred)))

    def test_readout_ttt_prediction_before_update(self):
        rng = np.random.default_rng(1)
        params = p5._init_params(rng, 8, 4, 3, 8, True)
        target = p5._init_target(params)
        o0 = rng.normal(size=(2, 8))
        o1 = rng.normal(size=(2, 8))
        a = np.eye(3)[rng.integers(0, 3, 2)]
        _, z0 = p5._encoder(o0, params)
        _, z1 = p5._encoder(o1, target)
        x = np.concatenate([z0, a], axis=1)
        frozen = p5._predictor(x, params)[2]
        pred, err, _, _ = p10.prequential_readout_ttt(
            params, target, o0, o1, a, 0.05, 5.0
        )
        self.assertTrue(np.allclose(pred[0], frozen[0]))
        self.assertAlmostEqual(err[0], float(np.mean((frozen[0] - z1[0]) ** 2)),
                               places=12)
        self.assertFalse(np.allclose(pred[1], frozen[1]))

    def test_full_predictor_ttt_prediction_before_update(self):
        rng = np.random.default_rng(2)
        params = p5._init_params(rng, 8, 4, 3, 8, True)
        target = p5._init_target(params)
        o0 = rng.normal(size=(2, 8))
        o1 = rng.normal(size=(2, 8))
        a = np.eye(3)[rng.integers(0, 3, 2)]
        _, z0 = p5._encoder(o0, params)
        x = np.concatenate([z0, a], axis=1)
        frozen = p5._predictor(x, params)[2]
        pred, err = p10.prequential_predictor_ttt(
            params, target, o0, o1, a, 0.05, 5.0
        )
        self.assertTrue(np.allclose(pred[0], frozen[0]))
        self.assertFalse(np.allclose(pred[1], frozen[1]))
        self.assertTrue(np.all(np.isfinite(err)))


class TestP10Report(unittest.TestCase):
    def test_run_p10_aggregates(self):
        rep = p10.run_p10(**_run_kwargs(seeds=2, seed_base=1))
        agg = rep["aggregate"]
        for method in p10.LATENT_METHODS:
            self.assertIn("mean", agg["one_step_latent"][method]["mse_tail"])
        for method in p10.OBS_METHODS:
            self.assertIn("mean", agg["one_step_obs"][method]["mse_tail"])
        for key in p10.PAIR_KEYS:
            self.assertIn("diff", agg["paired"][key])
            self.assertEqual(agg["paired"][key]["n_seeds"], 2)
        self.assertIn("probe_r2", agg["source_diagnostics"])
        self.assertFalse(rep["config"]["closed_loop"])
        self.assertEqual(rep["config"]["experiment_kind"],
                         "synthetic_dynamics_shift_representation_ttt")
        md = p10._render_md(rep)
        self.assertIn("P10", md)
        self.assertIn("rep_readout_ttt", md)

    def test_cli_writes_json_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = p10.main([
                "--seeds", "1", "--dim", "4", "--actions", "3",
                "--source-envs", "2", "--source-n", "30",
                "--trajectories", "5", "--horizon", "6", "--warmup", "4",
                "--eval-trajectories", "2", "--bootstrap", "20",
                "--block-size", "5", "--o-dim", "8", "--z-dim", "4",
                "--rep-hidden", "8", "--rep-steps", "40", "--rep-batch", "16",
                "--direct-hidden", "8", "--direct-steps", "40",
                "--direct-batch", "16", "--out-dir", str(out),
            ])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p10_rep_ttt_shift0.6_*.json"))
            mds = list(out.glob("p10_rep_ttt_shift0.6_*.md"))
            self.assertEqual(len(jsons), 1)
            self.assertEqual(len(mds), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["report_meta"]["synthetic"])
            self.assertEqual(report["config"]["experiment_kind"],
                             "synthetic_dynamics_shift_representation_ttt")
            self.assertIn("合成玩具实验", mds[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
