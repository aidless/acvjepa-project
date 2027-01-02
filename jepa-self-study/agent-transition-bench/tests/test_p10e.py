"""P10e tests: readout-loss diagnostic, only-readout-changes invariant, CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from atb import p10_rep_ttt as p10
from atb import p10e_readout_loss as p10e


TINY = [
    "--seeds", "1", "--seed-base", "42", "--dim", "4", "--actions", "3",
    "--source-envs", "2", "--source-n", "30", "--shift", "0.6",
    "--trajectories", "5", "--horizon", "6", "--warmup", "4",
    "--eval-trajectories", "2", "--bootstrap", "20", "--o-dim", "8",
    "--z-dim", "2", "--rep-hidden", "8", "--rep-steps", "40",
    "--rep-batch", "16", "--rep-lr", "0.005", "--rep-ttt-lr", "0.01",
    "--direct-hidden", "8", "--direct-steps", "40", "--direct-batch", "16",
    "--direct-lr", "0.02", "--direct-ttt-lr", "0.01", "--grad-clip", "5.0",
]


class TestP10e(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = p10.parse_args(TINY)
        cls.rep = p10e.run_p10e(cls.args)

    def test_report_semantics(self):
        cfg = self.rep["config"]
        self.assertEqual(
            cfg["experiment_kind"],
            "synthetic_dynamics_shift_readout_loss_diagnostic",
        )
        self.assertFalse(cfg["closed_loop"])
        self.assertEqual(cfg["readout_loss_arms"], ["latent", "obs"])
        for arm in ("latent", "obs"):
            for key in p10e.METRIC_KEYS:
                self.assertIn("mean", self.rep["arms"][arm][key])
            self.assertEqual(self.rep["arms"][arm]["readout_minus_direct"]["n_seeds"], 1)
        md = p10e._render_md(self.rep)
        self.assertIn("P10e", md)
        self.assertIn("obs arm", md)

    def test_only_the_readout_arm_may_change(self):
        # Predictor-TTT, frozen and direct baselines must be bit-identical
        # across the two loss arms; only the readout arm may differ.
        for key in ("obs_predictor_mse_tail", "obs_frozen_mse_tail",
                    "direct_obs_ttt_mse_tail"):
            diff = self.rep["paired_obs_minus_latent"][key]["obs_minus_latent"]["mean"]
            self.assertAlmostEqual(diff, 0.0, places=12, msg=key)

    def test_default_is_latent_and_unknown_loss_raises(self):
        kw = p10e._args_to_kwargs(self.args)
        base = p10.run_p10(**kw)
        self.assertEqual(base["config"]["readout_loss"], "latent")
        with self.assertRaises(ValueError):
            p10.run_p10(**kw, readout_loss="bogus")

    def test_cli_writes_json_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = p10e.main(TINY + ["--out-dir", str(out)])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p10e_readout_loss_shift0.6_latentvsobs_*.json"))
            self.assertEqual(len(jsons), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["report_meta"]["synthetic"])
            mds = list(out.glob("p10e_readout_loss_shift0.6_latentvsobs_*.md"))
            self.assertIn("合成玩具实验", mds[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
