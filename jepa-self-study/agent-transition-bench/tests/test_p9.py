"""P9 tests: synthetic dynamics shift, online Ridge invariant, TTT vs frozen,
OOD residual AUROC, rollout improvement, report/CLI artifacts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atb import p9_ttt_shift as p9


def _cfg(**over) -> dict:
    base = dict(
        dim=8, n_actions=5, source_envs=4, source_n=150, source_eval_n=100,
        source_var=0.12, shift=0.6, trajectories=40, horizon=20, warmup=20,
        eval_trajectories=20, ridge_alpha=1.0, noise=0.05, bootstrap=200,
        block_size=25, rollout_horizon=4,
    )
    base.update(over)
    return base


class TestP9Data(unittest.TestCase):
    def test_env_and_transition_shapes_finite(self):
        rng = np.random.default_rng(0)
        A, B0 = p9.make_env_params(rng, dim=6, n_actions=4)
        self.assertEqual(A.shape, (6, 6))
        self.assertEqual(B0.shape, (4, 6))
        d = p9.generate_transitions(rng, A, B0, n=50, dim=6)
        self.assertEqual(d["states"].shape, (50, 6))
        self.assertEqual(d["next_states"].shape, (50, 6))
        self.assertEqual(d["actions"].shape, (50,))
        for key in ("states", "next_states"):
            self.assertTrue(np.all(np.isfinite(d[key])))
        self.assertTrue(((d["actions"] >= 0) & (d["actions"] < 4)).all())

    def test_deterministic_given_seed(self):
        rng1 = np.random.default_rng(7)
        rng2 = np.random.default_rng(7)
        A1, B1 = p9.make_env_params(rng1, 5, 3)
        A2, B2 = p9.make_env_params(rng2, 5, 3)
        self.assertTrue(np.allclose(A1, A2) and np.allclose(B1, B2))
        t1 = p9.generate_trajectories(rng1, A1, B1, 3, 5, 5)
        t2 = p9.generate_trajectories(rng2, A2, B2, 3, 5, 5)
        for a, b in zip(t1, t2):
            self.assertTrue(np.allclose(a["states"], b["states"]))
            self.assertTrue(np.array_equal(a["actions"], b["actions"]))

    def test_trajectory_shapes_and_flatten_groups(self):
        rng = np.random.default_rng(1)
        A, B = p9.make_env_params(rng, 4, 3)
        trajs = p9.generate_trajectories(rng, A, B, n_traj=4, horizon=3, dim=4)
        self.assertEqual(len(trajs), 4)
        for t in trajs:
            self.assertEqual(t["states"].shape, (4, 4))
            self.assertEqual(t["actions"].shape, (3,))
        flat = p9.flatten_trajectories(trajs, n_actions=3)
        self.assertEqual(len(flat["states"]), 12)
        self.assertEqual(list(flat["groups"]), [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    def test_features_shape_and_intercept(self):
        s = np.zeros((3, 4))
        a = np.array([0, 2, 1])
        x = p9.make_features(s, a, n_actions=3)
        self.assertEqual(x.shape, (3, 4 + 3 + 1))
        self.assertTrue(np.allclose(x[:, 4:7].sum(axis=1), 1.0))
        self.assertTrue(np.allclose(x[:, -1], 1.0))


class TestP9Ridge(unittest.TestCase):
    def test_incremental_equals_batch(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(40, 6))
        y = rng.normal(size=(40, 3))
        batch = p9.fit_ridge(x, y, alpha=1.5, feature_dim=6)
        sec = p9.RidgeAccumulator(6)
        for i in range(len(x)):
            sec.add(x[i : i + 1], y[i : i + 1])
        self.assertTrue(np.allclose(batch.theta(1.5), sec.theta(1.5), atol=1e-9))
        self.assertEqual(sec.n, 40)

    def test_prediction_uses_theta(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(20, 5))
        y = rng.normal(size=(20, 2))
        acc = p9.fit_ridge(x, y, alpha=1.0, feature_dim=5)
        pred = acc.predict(x[:3], 1.0)
        self.assertTrue(np.allclose(pred, x[:3] @ acc.theta(1.0)))

    def test_copy_is_deep(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(10, 4))
        y = rng.normal(size=(10, 2))
        src = p9.fit_ridge(x, y, alpha=1.0, feature_dim=4)
        dst = p9.RidgeAccumulator(4)
        dst.copy_from(src)
        before = src.theta(1.0).copy()
        dst.add(np.ones((1, 4)), np.ones((1, 2)))
        self.assertTrue(np.allclose(src.theta(1.0), before))


class TestP9Experiment(unittest.TestCase):
    def test_run_seed_keys_and_finiteness(self):
        r = p9.run_seed(0, _cfg())
        for key in ("seed", "one_step", "ttt_vs_frozen_bootstrap",
                    "adaptation_curve_ttt", "rollout", "ood"):
            self.assertIn(key, r)
        for method in p9.METHODS:
            self.assertIn(method, r["one_step"])
            self.assertTrue(np.isfinite(r["one_step"][method]["mse"]))
        self.assertEqual(len(r["rollout"]["source_frozen"]), 4)
        self.assertTrue(np.isfinite(r["ood"]["auroc"]))

    def test_ttt_beats_frozen_under_shift(self):
        r = p9.run_seed(0, _cfg(shift=0.6))
        self.assertLess(r["one_step"]["ttt_online"]["mse"],
                        r["one_step"]["source_frozen"]["mse"])
        self.assertLess(r["ttt_vs_frozen_bootstrap"]["diff"], 0.0)
        self.assertLess(r["ttt_vs_frozen_bootstrap"]["ci95_high"], 0.0)

    def test_adaptation_curve_improves(self):
        r = p9.run_seed(0, _cfg(shift=0.6))
        curve = r["adaptation_curve_ttt"]
        self.assertGreater(len(curve), 3)
        self.assertLess(curve[-1], curve[0])

    def test_rollout_improves_with_adaptation(self):
        r = p9.run_seed(0, _cfg(shift=0.6))
        frozen_last = r["rollout"]["source_frozen"][-1]
        adapted_last = r["rollout"]["ttt_online_final"][-1]
        self.assertLess(adapted_last, frozen_last)

    def test_ood_separates_shifted_target(self):
        shifted = p9.run_seed(0, _cfg(shift=0.6))
        control = p9.run_seed(0, _cfg(shift=0.12))  # shift == source_var
        self.assertGreater(shifted["ood"]["auroc"], 0.9)
        self.assertGreater(shifted["ood"]["target_flag_rate"], 0.6)
        self.assertLess(control["ood"]["target_flag_rate"], 0.4)
        self.assertGreater(shifted["ood"]["auroc"], control["ood"]["auroc"] + 0.2)

    def test_deterministic(self):
        a = p9.run_seed(0, _cfg())
        b = p9.run_seed(0, _cfg())
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))


class TestP9Report(unittest.TestCase):
    def test_run_p9_aggregates(self):
        rep = p9.run_p9(
            seeds=2, seed_base=1, dim=6, n_actions=4, source_envs=3,
            source_n=80, source_var=0.12, shift=0.6, trajectories=20,
            horizon=10, warmup=10, eval_trajectories=8, ridge_alpha=1.0,
            noise=0.05, bootstrap=50, block_size=10, rollout_horizon=3,
        )
        agg = rep["aggregate"]
        for method in p9.METHODS:
            self.assertIn("mean", agg["one_step"][method]["mse"])
        self.assertIn("mean", agg["one_step"]["ttt_vs_frozen_bootstrap_mse_diff"])
        # 20 trajectories × 10 steps = 200 rows, block_size=10 => 20 blocks.
        self.assertEqual(len(agg["adaptation_curve_ttt"]["mean"]), 20)
        self.assertEqual(len(agg["rollout"]["source_frozen"]), 3)
        self.assertIn("auroc", agg["ood"])
        self.assertFalse(rep["config"]["closed_loop"])
        md = p9._render_md(rep)
        self.assertIn("P9", md)
        self.assertIn("TTT", md)

    def test_control_boundary_note(self):
        rep = p9.run_p9(
            seeds=1, seed_base=1, dim=5, n_actions=3, source_envs=2,
            source_n=60, source_var=0.12, shift=0.12, trajectories=10,
            horizon=8, warmup=8, eval_trajectories=4, ridge_alpha=1.0,
            noise=0.05, bootstrap=20, block_size=8, rollout_horizon=2,
        )
        self.assertIn("In-distribution control", rep["boundary_note"])

    def test_cli_writes_json_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = p9.main([
                "--seeds", "1", "--dim", "6", "--actions", "4",
                "--source-envs", "3", "--source-n", "80",
                "--trajectories", "20", "--horizon", "10", "--warmup", "10",
                "--eval-trajectories", "8", "--bootstrap", "30",
                "--block-size", "10", "--rollout-horizon", "3",
                "--out-dir", str(out),
            ])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p9_ttt_shift_shift0.6_*.json"))
            mds = list(out.glob("p9_ttt_shift_shift0.6_*.md"))
            self.assertEqual(len(jsons), 1)
            self.assertEqual(len(mds), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["report_meta"]["synthetic"])
            self.assertFalse(report["config"]["closed_loop"])
            self.assertEqual(report["config"]["experiment_kind"],
                             "synthetic_dynamics_shift_ttt_ood")
            self.assertIn("合成玩具实验", mds[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
