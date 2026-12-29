"""P9c tests: shared stream with P9b, LOEO calibration runs, CLI artifacts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from atb import p9b_neural_ttt as p9b
from atb import p9c_ood_calibration as p9c


def _args(**over) -> dict:
    base = dict(
        seeds=1, seed_base=42, dim=4, n_actions=3, source_envs=2,
        source_n=30, source_var=0.12, shift=0.12, ridge_alpha=1.0,
        noise=0.05, trajectories=5, horizon=6, eval_trajectories=2,
        mlp_hidden=8, mlp_source_steps=60, mlp_batch=16,
        mlp_lr=0.02, grad_clip=5.0,
    )
    base.update(over)
    return base


def _seed_cfg(**over) -> dict:
    base = _args()
    base.update(dict(source_eval_n=100))
    base.update(over)
    return base


class TestP9c(unittest.TestCase):
    def test_full_models_match_p9b(self):
        seed = 42
        cfg_c = _seed_cfg()
        cfg_b = dict(cfg_c)
        cfg_b.update(dict(
            warmup=4, bootstrap=20, block_size=5, rollout_horizon=2,
            mlp_ttt_lr=0.01, mlp_oracle_steps=60,
        ))
        rb = p9b.run_seed(seed, cfg_b)
        rc = p9c.run_seed(seed, cfg_c)
        for family in ("ridge", "mlp"):
            self.assertAlmostEqual(
                rc["models"][family]["residual_mean"]["pooled_source_eval"],
                rb["ood"][family]["source_residual_mean"],
                places=12,
            )
            self.assertAlmostEqual(
                rc["models"][family]["residual_mean"]["target"],
                rb["ood"][family]["target_residual_mean"],
                places=12,
            )

    def test_loeo_rows_and_rates(self):
        rep = p9c.run_seed(42, _seed_cfg())
        self.assertEqual(rep["n_loeo_calibration_rows"], rep["n_source_envs"] * 100)
        self.assertEqual(len(rep["models"]["ridge"]["residual_mean"]["loeo_by_env"]),
                         rep["n_source_envs"])
        for family in ("ridge", "mlp"):
            m = rep["models"][family]
            self.assertGreater(m["threshold"]["leave_one_env_out"], 0)
            self.assertGreater(m["threshold"]["pooled_source_eval"], 0)
            for cal in ("pooled_source_eval", "leave_one_env_out"):
                for key, val in m["flag_rate"][cal].items():
                    self.assertGreaterEqual(val, 0.0, msg=f"{family}/{cal}/{key}")
                    self.assertLessEqual(val, 1.0, msg=f"{family}/{cal}/{key}")
            self.assertGreaterEqual(m["auroc_pooled_reference"], 0.0)
            self.assertLessEqual(m["auroc_pooled_reference"], 1.0)

    def test_deterministic(self):
        a = p9c.run_seed(7, _seed_cfg())
        b = p9c.run_seed(7, _seed_cfg())
        for family in ("ridge", "mlp"):
            self.assertEqual(a["models"][family]["threshold"], b["models"][family]["threshold"])
            self.assertEqual(a["models"][family]["auroc_pooled_reference"],
                             b["models"][family]["auroc_pooled_reference"])

    def test_aggregate(self):
        rep = p9c.run_p9c(**{**_args(seeds=2), "seed_base": 1})
        agg = rep["aggregate"]
        for family in ("ridge", "mlp"):
            self.assertIn("mean", agg["models"][family]["threshold"]["leave_one_env_out"])
            self.assertIn("target", agg["models"][family]["flag_rate"]["leave_one_env_out"])
        self.assertEqual(len(rep["per_seed"]), 2)
        self.assertFalse(rep["config"]["closed_loop"])
        self.assertEqual(rep["config"]["experiment_kind"],
                         "synthetic_dynamics_shift_ood_calibration")
        md = p9c._render_md(rep)
        self.assertIn("P9c", md)
        self.assertIn("leave_one_env_out", md + json.dumps(rep["per_seed"][0]))

    def test_cli_writes_json_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = p9c.main([
                "--seeds", "1", "--dim", "4", "--actions", "3",
                "--source-envs", "2", "--source-n", "30", "--shift", "0.12",
                "--trajectories", "5", "--horizon", "6",
                "--eval-trajectories", "2", "--mlp-hidden", "8",
                "--mlp-source-steps", "60", "--mlp-batch", "16",
                "--out-dir", str(out),
            ])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p9c_ood_calibration_shift0.12_*.json"))
            mds = list(out.glob("p9c_ood_calibration_shift0.12_*.md"))
            self.assertEqual(len(jsons), 1)
            self.assertEqual(len(mds), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["report_meta"]["synthetic"])
            self.assertEqual(report["config"]["experiment_kind"],
                             "synthetic_dynamics_shift_ood_calibration")
            self.assertIn("合成玩具实验", mds[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
