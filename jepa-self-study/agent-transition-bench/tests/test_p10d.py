"""P10d tests: final capacity point wrapper, P10c continuity gate, CLI."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from atb import p10c_capacity as p10c
from atb import p10d_capacity32 as p10d


def _run_kwargs(**over) -> dict:
    base = dict(
        seeds=1, seed_base=42, dim=4, n_actions=3, source_envs=2,
        source_n=30, source_var=0.12, shift=0.6, trajectories=5,
        horizon=6, warmup=4, eval_trajectories=2, ridge_alpha=1.0,
        noise=0.05, bootstrap=20, o_dim=8, obs_noise=0.10,
        rep_hidden=8, rep_steps=40, rep_batch=16, rep_lr=0.005,
        ema_tau=0.99, rep_ttt_lr=0.01, direct_hidden=8,
        direct_steps=40, direct_batch=16, direct_lr=0.02,
        direct_ttt_lr=0.01, grad_clip=5.0, decoder_alpha=0.01,
        dec_hidden=8, dec_steps=40, dec_batch=16, dec_lr=0.02,
    )
    base.update(over)
    return base


class TestP10d(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kw = _run_kwargs()
        cls.p10c_rep = p10c.run_p10c(z_dim_small=2, z_dim_large=16, **cls.kw)
        cls.rep = p10d.run_p10d(p10c_report=cls.p10c_rep, **cls.kw)

    def test_z16_arm_reproduces_p10c_large_arm(self):
        cont = self.rep["config"]["continuity_with_p10c"]
        self.assertTrue(cont["verified"])
        self.assertEqual(cont["tolerance"], p10d.CONTINUITY_TOL)
        self.assertLessEqual(cont["max_abs_diff"], p10d.CONTINUITY_TOL)
        self.assertEqual(self.rep["config"]["z_dim_small"], 16)
        self.assertEqual(self.rep["config"]["z_dim_large"], 32)

    def test_continuity_gate_rejects_tampered_p10c(self):
        tampered = copy.deepcopy(self.p10c_rep)
        key = p10c.METRIC_KEYS[0]
        tampered["arms"]["cap_large"][key]["mean"] += 1e-3
        diff = p10d.continuity_max_abs_diff(self.rep["arms"]["cap_small"],
                                            tampered["arms"]["cap_large"])
        self.assertGreater(diff, p10d.CONTINUITY_TOL)
        # the gate itself must refuse, not just report a large diff
        with self.assertRaises(ValueError):
            p10d.run_p10d(p10c_report=tampered, **self.kw)

    def test_report_semantics_and_md(self):
        cfg = self.rep["config"]
        self.assertEqual(
            cfg["experiment_kind"],
            "synthetic_dynamics_shift_representation_capacity_final_point",
        )
        self.assertFalse(cfg["closed_loop"])
        for arm in ("cap_small", "cap_large"):
            for key in p10c.METRIC_KEYS:
                self.assertIn("mean", self.rep["arms"][arm][key])
        md = p10d._render_md(self.rep)
        self.assertIn("P10d", md)
        self.assertIn("P10c 连续性检查", md)

    def test_cli_writes_json_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = p10d.main([
                "--seeds", "1", "--dim", "4", "--actions", "3",
                "--source-envs", "2", "--source-n", "30",
                "--trajectories", "5", "--horizon", "6", "--warmup", "4",
                "--eval-trajectories", "2", "--bootstrap", "20",
                "--o-dim", "8",
                "--rep-hidden", "8", "--rep-steps", "40", "--rep-batch", "16",
                "--direct-hidden", "8", "--direct-steps", "40",
                "--direct-batch", "16", "--dec-hidden", "8", "--dec-steps", "40",
                "--dec-batch", "16", "--out-dir", str(out),
            ])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p10d_capacity32_shift0.6_z16to32_*.json"))
            self.assertEqual(len(jsons), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["report_meta"]["synthetic"])
            self.assertNotIn("continuity_with_p10c", report["config"])


if __name__ == "__main__":
    unittest.main()
