"""P10c tests: capacity diagnostic wrapper, equal-arm sanity, CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atb import p10c_capacity as p10c


def _run_kwargs(**over) -> dict:
    base = dict(
        seeds=1, seed_base=42, dim=4, n_actions=3, source_envs=2,
        source_n=30, source_var=0.12, shift=0.6, trajectories=5,
        horizon=6, warmup=4, eval_trajectories=2, ridge_alpha=1.0,
        noise=0.05, bootstrap=20, o_dim=8, obs_noise=0.10,
        z_dim_small=2, z_dim_large=4, rep_hidden=8, rep_steps=40,
        rep_batch=16, rep_lr=0.005, ema_tau=0.99, rep_ttt_lr=0.01,
        direct_hidden=8, direct_steps=40, direct_batch=16,
        direct_lr=0.02, direct_ttt_lr=0.01, grad_clip=5.0,
        decoder_alpha=0.01, dec_hidden=8, dec_steps=40, dec_batch=16,
        dec_lr=0.02,
    )
    base.update(over)
    return base


class TestP10c(unittest.TestCase):
    def test_equal_dims_give_zero_paired_diff(self):
        rep = p10c.run_p10c(**_run_kwargs(z_dim_small=4, z_dim_large=4))
        for key, val in rep["paired_large_minus_small"].items():
            self.assertAlmostEqual(val["large_minus_small"]["mean"], 0.0, places=12,
                                   msg=key)
            self.assertEqual(val["n_seeds_large_lower"], 0)

    def test_arms_aggregate(self):
        rep = p10c.run_p10c(**_run_kwargs(seeds=2, seed_base=1))
        self.assertEqual(len(rep["config"]["seeds"]), 2)
        for arm in ("cap_small", "cap_large"):
            for key in p10c.METRIC_KEYS:
                self.assertIn("mean", rep["arms"][arm][key])
                self.assertTrue(np.isfinite(rep["arms"][arm][key]["mean"]), msg=key)
            self.assertEqual(rep["arms"][arm]["readout_minus_direct"]["n_seeds"], 2)
        self.assertFalse(rep["config"]["closed_loop"])
        self.assertEqual(
            rep["config"]["experiment_kind"],
            "synthetic_dynamics_shift_representation_capacity_diagnostic",
        )
        md = p10c._render_md(rep)
        self.assertIn("P10c", md)
        self.assertIn("z_dim", md)

    def test_cli_writes_json_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = p10c.main([
                "--seeds", "1", "--dim", "4", "--actions", "3",
                "--source-envs", "2", "--source-n", "30",
                "--trajectories", "5", "--horizon", "6", "--warmup", "4",
                "--eval-trajectories", "2", "--bootstrap", "20",
                "--o-dim", "8", "--z-dim-small", "2", "--z-dim-large", "4",
                "--rep-hidden", "8", "--rep-steps", "40", "--rep-batch", "16",
                "--direct-hidden", "8", "--direct-steps", "40",
                "--direct-batch", "16", "--dec-hidden", "8", "--dec-steps", "40",
                "--dec-batch", "16", "--out-dir", str(out),
            ])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p10c_capacity_shift0.6_z2to4_*.json"))
            mds = list(out.glob("p10c_capacity_shift0.6_z2to4_*.md"))
            self.assertEqual(len(jsons), 1)
            self.assertEqual(len(mds), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["report_meta"]["synthetic"])
            self.assertIn("合成玩具实验", mds[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
