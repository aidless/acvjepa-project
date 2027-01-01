"""P10f tests: z=32 readout-loss interaction, P10d continuity gate, CLI."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from atb import p10e_readout_loss as p10e
from atb import p10f_combined as p10f

TINY = [
    "--seeds", "1", "--seed-base", "42", "--dim", "4", "--actions", "3",
    "--source-envs", "2", "--source-n", "30", "--shift", "0.6",
    "--trajectories", "5", "--horizon", "6", "--warmup", "4",
    "--eval-trajectories", "2", "--bootstrap", "20", "--o-dim", "8",
    "--z-dim", "32", "--rep-hidden", "8", "--rep-steps", "40",
    "--rep-batch", "16", "--rep-lr", "0.005", "--rep-ttt-lr", "0.01",
    "--direct-hidden", "8", "--direct-steps", "40", "--direct-batch", "16",
    "--direct-lr", "0.02", "--direct-ttt-lr", "0.01", "--grad-clip", "5.0",
]


def _ref_from(report: dict) -> dict:
    lat = report["arms"]["latent"]
    return {"arms": {"cap_large": {
        "obs_readout_linear": lat["obs_readout_mse_tail"],
        "direct_obs_ttt": lat["direct_obs_ttt_mse_tail"],
        "readout_minus_direct": {"diff": lat["readout_minus_direct"]["diff"]},
    }}}


class TestP10f(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = p10f.parse_args(TINY)
        cls.base = p10e.run_p10e(cls.args)
        cls.ref = _ref_from(cls.base)
        cls.rep = p10f.run_p10f(cls.args, cls.ref)

    def test_report_and_continuity(self):
        cfg = self.rep["config"]
        self.assertEqual(cfg["z_dim"], 32)
        self.assertEqual(
            cfg["experiment_kind"],
            "synthetic_dynamics_shift_readout_loss_capacity_interaction",
        )
        self.assertFalse(cfg["closed_loop"])
        cont = cfg["continuity_with_p10d"]
        self.assertTrue(cont["verified"])
        self.assertEqual(cont["max_abs_diff"], 0.0)
        md = p10f._render_md(self.rep)
        self.assertIn("P10f", md)
        self.assertIn("P10d 连续性检查", md)

    def test_continuity_gate_rejects_tampered_ref(self):
        bad = copy.deepcopy(self.ref)
        bad["arms"]["cap_large"]["obs_readout_linear"]["mean"] += 1e-3
        self.assertGreater(p10f.continuity_max_abs_diff(self.rep, bad),
                           p10f.CONTINUITY_TOL)
        with self.assertRaises(ValueError):
            p10f.run_p10f(self.args, bad)

    def test_z32_is_enforced(self):
        with self.assertRaises(SystemExit):
            p10f.parse_args(TINY + ["--z-dim", "8"])

    def test_real_cli_argv_is_honoured(self):
        fake = ["prog", "--shift", "0.12", "--seeds", "2",
                "--p10d-json", "x.json"]
        with mock.patch.object(sys, "argv", fake):
            args = p10f.parse_args()
        self.assertEqual(args.shift, 0.12)
        self.assertEqual(args.seeds, 2)
        self.assertEqual(args.p10d_json, "x.json")
        self.assertEqual(args.z_dim, 32)

    def test_cli_writes_json_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_path = root / "p10d.json"
            ref_path.write_text(json.dumps(self.ref), encoding="utf-8")
            rc = p10f.main(TINY + ["--p10d-json", str(ref_path),
                                   "--out-dir", str(root)])
            self.assertEqual(rc, 0)
            jsons = list(root.glob("p10f_combined_shift0.6_z32_interaction_*.json"))
            self.assertEqual(len(jsons), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["report_meta"]["synthetic"])
            self.assertTrue(report["config"]["continuity_with_p10d"]["verified"])
            mds = list(root.glob("p10f_combined_shift0.6_z32_interaction_*.md"))
            self.assertIn("合成玩具实验", mds[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
