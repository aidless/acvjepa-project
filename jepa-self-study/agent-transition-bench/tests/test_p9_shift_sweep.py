"""P9 shift sweep tests: dose rows, control marker, trend, CLI artifacts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from atb import p9_shift_sweep as sweep


def _run_kwargs(**over) -> dict:
    base = dict(
        shifts=[0.12, 0.6], seeds=1, seed_base=3, dim=4, n_actions=3,
        source_envs=2, source_n=30, source_var=0.12, trajectories=5,
        horizon=5, warmup=5, eval_trajectories=2, ridge_alpha=1.0,
        noise=0.05, bootstrap=20, block_size=5, rollout_horizon=2,
    )
    base.update(over)
    return base


class TestP9Sweep(unittest.TestCase):
    def test_rows_and_per_seed(self):
        rep = sweep.run_sweep(**_run_kwargs())
        self.assertEqual(len(rep["rows"]), 2)
        self.assertEqual(len(rep["per_seed"]), 2)
        self.assertTrue(rep["rows"][0]["is_control"])
        self.assertFalse(rep["rows"][1]["is_control"])
        for row in rep["rows"]:
            for key in ("frozen_mse", "ttt_mse", "oracle_mse", "ttt_minus_frozen",
                        "ood_auroc", "ood_target_flag_rate"):
                self.assertIn(key, row)
            self.assertIn("mean", row["ood_auroc"])
        self.assertEqual(len(rep["per_seed"]), rep["config"]["seeds"] * len(rep["config"]["shifts"]))
        for key, value in rep["trend"].items():
            self.assertTrue(-1.0 <= value <= 1.0, msg=key)

    def test_cli_writes_json_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = sweep.main([
                "--shifts", "0.12,0.6", "--seeds", "1", "--seed-base", "3",
                "--dim", "4", "--actions", "3", "--source-envs", "2",
                "--source-n", "30", "--trajectories", "5", "--horizon", "5",
                "--warmup", "5", "--eval-trajectories", "2",
                "--bootstrap", "20", "--block-size", "5",
                "--rollout-horizon", "2", "--out-dir", str(out),
            ])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p9_shift_sweep_n2_*.json"))
            mds = list(out.glob("p9_shift_sweep_n2_*.md"))
            self.assertEqual(len(jsons), 1)
            self.assertEqual(len(mds), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertEqual(len(report["rows"]), 2)
            self.assertFalse(report["config"]["closed_loop"])
            self.assertEqual(report["config"]["experiment_kind"],
                             "synthetic_dynamics_shift_ttt_ood_sweep")
            self.assertIn("剂量", mds[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
