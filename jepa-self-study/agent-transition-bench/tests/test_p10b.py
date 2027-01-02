"""P10b tests: decoder-floor diagnostics, consistency with P10, CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atb import p10_rep_ttt as p10
from atb import p10b_gap_diag as p10b


def _run_kwargs(**over) -> dict:
    base = dict(
        seeds=1, seed_base=42, dim=4, n_actions=3, source_envs=2,
        source_n=30, source_var=0.12, shift=0.6, trajectories=5,
        horizon=6, warmup=4, eval_trajectories=2, ridge_alpha=1.0,
        noise=0.05, bootstrap=20, o_dim=8, obs_noise=0.10, z_dim=4,
        rep_hidden=8, rep_steps=40, rep_batch=16, rep_lr=0.005,
        ema_tau=0.99, rep_ttt_lr=0.01, direct_hidden=8, direct_steps=40,
        direct_batch=16, direct_lr=0.02, direct_ttt_lr=0.01,
        grad_clip=5.0, decoder_alpha=0.01, dec_hidden=8, dec_steps=40,
        dec_batch=16, dec_lr=0.02,
    )
    base.update(over)
    return base


class TestP10b(unittest.TestCase):
    def test_linear_decoder_matches_p10(self):
        seed = 42
        kw = _run_kwargs()
        p10b_cfg = dict(kw)
        p10b_cfg["source_eval_n"] = 100
        p10b_cfg.update(dict(block_size=5, eval_trajectories=2))
        p10_kwargs = dict(kw)
        p10_kwargs.pop("seeds")
        p10_kwargs.pop("seed_base")
        for key in ("dec_hidden", "dec_steps", "dec_batch", "dec_lr"):
            p10_kwargs.pop(key, None)
        p10_kwargs.update(dict(block_size=5))
        rep10 = p10.run_p10(seeds=1, seed_base=seed, **p10_kwargs)
        r10b = p10b.run_seed(seed, p10b_cfg)
        for arm in ("frozen", "readout_ttt", "predictor_ttt"):
            self.assertAlmostEqual(
                r10b["p10_obs_tail"][arm]["linear"]["mse_tail"],
                rep10["per_seed"][0]["one_step_obs"][
                    {"frozen": "rep_frozen", "readout_ttt": "rep_readout_ttt",
                     "predictor_ttt": "rep_predictor_ttt"}[arm]]["mse_tail"],
                places=12,
            )
            self.assertAlmostEqual(
                r10b["p10_latent_tail_mse"][arm],
                rep10["per_seed"][0]["one_step_latent"][
                    {"frozen": "rep_frozen", "readout_ttt": "rep_readout_ttt",
                     "predictor_ttt": "rep_predictor_ttt"}[arm]]["mse_tail"],
                places=12,
            )
        self.assertAlmostEqual(
            r10b["direct_obs"]["ttt_mse_tail"],
            rep10["per_seed"][0]["one_step_obs"]["direct_obs_ttt"]["mse_tail"],
            places=12,
        )

    def test_floors_are_finite(self):
        r = p10b.run_seed(7, {**_run_kwargs(), "source_eval_n": 100})
        for kind in ("linear", "mlp"):
            for key in ("source_eval_mse", "target_true_mse"):
                self.assertTrue(np.isfinite(r["floors"][kind][key]))
                self.assertGreaterEqual(r["floors"][kind][key], 0.0)
        for arm in ("frozen", "readout_ttt", "predictor_ttt"):
            for kind in ("linear", "mlp"):
                self.assertTrue(np.isfinite(r["p10_obs_tail"][arm][kind]["mse_tail"]))

    def test_aggregate_and_report(self):
        rep = p10b.run_p10b(**_run_kwargs(seeds=2, seed_base=1))
        agg = rep["aggregate"]
        for kind in ("linear", "mlp"):
            self.assertIn("mean", agg["floors"][kind]["target_true_mse"])
        for arm in ("frozen", "readout_ttt", "predictor_ttt"):
            for kind in ("linear", "mlp"):
                self.assertIn("mean", agg["p10_obs_tail"][arm][kind]["mse_tail"])
        for key in p10b.PAIR_KEYS:
            self.assertIn("diff", agg["paired"][key])
        self.assertFalse(rep["config"]["closed_loop"])
        self.assertEqual(
            rep["config"]["experiment_kind"],
            "synthetic_dynamics_shift_representation_gap_diagnostics",
        )
        md = p10b._render_md(rep)
        self.assertIn("P10b", md)
        self.assertIn("floor", md)

    def test_cli_writes_json_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = p10b.main([
                "--seeds", "1", "--dim", "4", "--actions", "3",
                "--source-envs", "2", "--source-n", "30",
                "--trajectories", "5", "--horizon", "6", "--warmup", "4",
                "--eval-trajectories", "2", "--bootstrap", "20",
                "--o-dim", "8", "--z-dim", "4", "--rep-hidden", "8",
                "--rep-steps", "40", "--rep-batch", "16",
                "--direct-hidden", "8", "--direct-steps", "40",
                "--direct-batch", "16", "--dec-hidden", "8",
                "--dec-steps", "40", "--dec-batch", "16", "--out-dir", str(out),
            ])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p10b_gap_diag_shift0.6_*.json"))
            mds = list(out.glob("p10b_gap_diag_shift0.6_*.md"))
            self.assertEqual(len(jsons), 1)
            self.assertEqual(len(mds), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["report_meta"]["synthetic"])
            self.assertEqual(
                report["config"]["experiment_kind"],
                "synthetic_dynamics_shift_representation_gap_diagnostics",
            )
            self.assertIn("合成玩具实验", mds[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
