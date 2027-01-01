"""P10g tests: online encoder+TTT arm, backward compatibility, CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from atb import p10_rep_ttt as p10
from atb import p10g_encoder_ttt as p10g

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


class TestP10g(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = p10.parse_args(TINY)
        cls.rep = p10g.run_p10g(cls.args)

    def test_report_semantics(self):
        cfg = self.rep["config"]
        self.assertEqual(
            cfg["experiment_kind"],
            "synthetic_dynamics_shift_encoder_ttt_diagnostic",
        )
        self.assertTrue(cfg["encoder_ttt"])
        self.assertFalse(cfg["closed_loop"])
        for arm in p10g.METRIC_KEYS:
            self.assertTrue(
                __import__("numpy").isfinite(self.rep["metrics"][arm]["mean"]),
                msg=arm,
            )
        for key in p10g.PAIRED_KEYS:
            self.assertIn(key, self.rep["paired"])
        md = p10g._render_md(self.rep)
        self.assertIn("P10g", md)
        self.assertIn("rep_encoder_ttt", md)

    def test_default_report_has_no_encoder_arm(self):
        kw = p10.parse_args(TINY).__dict__.copy()
        kw.pop("out_dir", None)
        kw["n_actions"] = kw.pop("actions")
        base = p10.run_p10(**kw)
        self.assertNotIn("rep_encoder_ttt", base["per_seed"][0]["one_step_obs"])
        self.assertFalse(base["config"]["encoder_ttt"])

    def test_paired_matches_metric_difference(self):
        p = self.rep["paired"]["enc_minus_readout"]["diff"]["mean"]
        m = (self.rep["metrics"]["enc_obs_mse_tail"]["mean"] -
             self.rep["metrics"]["readout_obs_mse_tail"]["mean"])
        self.assertAlmostEqual(p, m, places=12)

    def test_cli_writes_json_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = p10g.main(TINY + ["--out-dir", str(out)])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p10g_encoder_ttt_shift0.6_enc_ttt_*.json"))
            self.assertEqual(len(jsons), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["report_meta"]["synthetic"])
            mds = list(out.glob("p10g_encoder_ttt_shift0.6_enc_ttt_*.md"))
            self.assertIn("合成玩具实验", mds[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
