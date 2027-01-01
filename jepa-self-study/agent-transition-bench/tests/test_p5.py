"""P5 tests: data shapes/finiteness, EMA direction, target stop-gradient,
training loss descent, CLI artifacts, unseen-action all-zero boundary."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atb import p5_neural_jepa as p5


class TestP5Data(unittest.TestCase):
    def test_data_shapes_and_finite(self):
        data = p5.make_jepa_data(seed=1, n=256, s_dim=4, a_dim=3, o_dim=16)
        self.assertEqual(data["o0"].shape, (256, 16))
        self.assertEqual(data["o1"].shape, (256, 16))
        self.assertEqual(data["s0"].shape, (256, 4))
        self.assertEqual(data["s1"].shape, (256, 4))
        self.assertEqual(data["a"].shape, (256, 3))
        for key in ("o0", "o1", "s0", "s1", "a"):
            self.assertTrue(np.all(np.isfinite(data[key])))
        # One-hot rows sum to one.
        self.assertTrue(np.allclose(data["a"].sum(axis=1), 1.0))

    def test_unseen_action_all_zero(self):
        data = p5.make_jepa_data(seed=3, n=512, s_dim=4, a_dim=3, o_dim=16)
        tr, te = p5.split_heldout_action(data, held=2)
        self.assertTrue((data["act_idx"][te] == 2).all())
        seen = set(int(x) for x in data["act_idx"][tr])
        self.assertNotIn(2, seen)
        a_te = p5.encode_actions(data["act_idx"][te], seen, 3)
        # Unseen action row: vocabulary absent at train time => all-zero block.
        self.assertEqual(a_te.shape, (len(te), 3))
        self.assertTrue(np.allclose(a_te, 0.0))


class TestP5Model(unittest.TestCase):
    def test_ema_update_direction_and_tau(self):
        rng = np.random.default_rng(0)
        params = p5._init_params(rng, o_dim=16, z_dim=6, a_dim=3, hidden=12,
                                 use_action=True)
        target = p5._init_target(params)
        params["E_W"] = np.ones_like(params["E_W"])
        target["E_W"] = np.zeros_like(target["E_W"])
        p5._ema_update(target, params, tau=0.9)
        # target <- tau * target + (1 - tau) * online = 0.1 * ones.
        self.assertTrue(np.allclose(target["E_W"], 0.1 * np.ones_like(target["E_W"])))

    def test_target_receives_no_gradient(self):
        rng = np.random.default_rng(0)
        params = p5._init_params(rng, o_dim=16, z_dim=6, a_dim=3, hidden=12,
                                 use_action=True)
        target = p5._init_target(params)
        # Target holds encoder weights only; predictor has no target copy.
        self.assertEqual(set(target.keys()), {"E_W", "E_b"})
        # Detached copies: optimizer must never mutate the target arrays.
        self.assertIsNot(target["E_W"], params["E_W"])
        target_w_before = target["E_W"].copy()

        opt = p5._Adam(params, lr=1e-3, clip=1.0)
        grads = {k: np.ones_like(v) for k, v in params.items()}
        # Target encoder weights live only in the detached target dict; the
        # optimizer parameter dict and gradient dict contain the online model.
        self.assertTrue(all(k.startswith(("E_", "P_")) for k in params))
        opt.step(params, grads)
        self.assertTrue(np.allclose(target["E_W"], target_w_before))

    def test_loss_decreases_on_fixed_seed(self):
        data = p5.make_jepa_data(seed=7, n=512, s_dim=4, a_dim=3, o_dim=16)
        tr, te = p5.split_random(data, seed=7)
        cfg = {
            "seed": 7, "action": True, "ema": True, "z_dim": 6, "a_dim": 3,
            "o_dim": 16, "hidden": 12, "steps": 150, "batch": 128, "lr": 1e-3,
            "ema_tau": 0.996, "var_w": 0.0, "cov_w": 0.0, "gamma": 1.0,
            "grad_clip": 1.0,
        }
        res = p5.run_variant(data, tr, te, cfg, "action_ema")
        m = res["metrics"]
        self.assertLess(m["train_loss_tail"], m["train_loss_head"])
        # Target encoder keys stay separate from online predictor keys.
        self.assertEqual(res["target_keys"], ["E_W", "E_b"])
        self.assertIn("P_W1", res["online_keys"])


class TestP5CLI(unittest.TestCase):
    def test_cli_writes_json_md_with_required_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = p5.main([
                "--mode", "random", "--seeds", "2", "--steps", "80",
                "--batch", "64", "--n-data", "512", "--s-dim", "4",
                "--actions", "3", "--o-dim", "16", "--z-dim", "6",
                "--hidden", "12", "--out-dir", str(out),
            ])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p5_neural_jepa_*.json"))
            mds = list(out.glob("p5_neural_jepa_*.md"))
            self.assertEqual(len(jsons), 1)
            self.assertEqual(len(mds), 1)

            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["report_meta"]["synthetic"])
            self.assertFalse(report["config"]["closed_loop"])
            self.assertEqual(report["config"]["teacher_forced"], "not_applicable")

            variants = report["aggregate"]
            self.assertEqual(len(variants), 4)
            for block in variants.values():
                for metric in p5.METRIC_KEYS:
                    self.assertIn(metric, block["mean"])
                    self.assertIn("mean", block["mean"][metric])
                    self.assertIn("std", block["mean"][metric])
            self.assertIn("per_seed", report)
            self.assertIn("boundary_note", report)

            md_text = mds[0].read_text(encoding="utf-8")
            self.assertIn("合成玩具实验", md_text)

    def test_held_out_report_carries_boundary_note(self):
        report = p5.run_p5(
            mode="held_out_action", seeds=1, seed_base=1, steps=60, batch=64,
            n_data=512, s_dim=4, a_dim=3, o_dim=16, z_dim=6, hidden=12,
            lr=1e-3, ema_tau=0.996, var_w=0.0, cov_w=0.0, gamma=1.0,
            grad_clip=1.0,
        )
        self.assertTrue(report["boundary_note"])
        self.assertIn("coverage boundary", report["boundary_note"])
        self.assertFalse(report["config"]["closed_loop"])


if __name__ == "__main__":
    unittest.main()
