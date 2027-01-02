"""P8 tests: gate statuses, blockers, health, prediction validity, coverage,
CLI exit codes, and serializable gate.json / gate.md artifacts.

Only NumPy + standard library; offline; no external model calls.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atb import p8_real_vector_gate as p8
from atb import real_vector_gate as gate


def _rec(traj: str, step: int, state, nxt, **extra) -> dict[str, object]:
    row: dict[str, object] = {
        "trajectory_id": traj,
        "step": step,
        "timestamp": f"2026-12-27T09:{ti_min(step):02d}:00Z",
        "state": np.asarray(state, dtype=float),
        "next_state": np.asarray(nxt, dtype=float),
    }
    row.update(extra)
    return row


def ti_min(step: int) -> int:
    return 10 + step


def _healthy_records(seed: int = 0, n_traj: int = 5, steps: int = 3,
                     dim: int = 6) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    for ti in range(n_traj):
        for s in range(steps):
            st = rng.normal(size=dim)
            nx = st + 0.2 * rng.normal(size=dim)
            records.append(_rec(f"t{ti}", s, st, nx))
    return records


def _metrics(state_cos: float = 0.22, action_cos: float = 0.38,
             ci_low: float = 0.05, ci_high: float = 0.27,
             train_ids=None, test_ids=None, unseen_action: int = 0,
             unseen_tool: int = 0, zero_onehot: float = 0.0,
             n_test_rows: int = 6, n_test_traj: int = 2,
             bootstrap_unit: str = "trajectory") -> dict[str, object]:
    methods = {
        "global_mean": {"cosine": {"mean": 0.10}, "mse": {"mean": 0.80},
                        "hit_at_5": {"mean": 0.50}},
        "identity": {"cosine": {"mean": 0.05}, "mse": {"mean": 0.90},
                     "hit_at_5": {"mean": 0.40}},
        "state_only_ridge": {"cosine": {"mean": state_cos}, "mse": {"mean": 0.60},
                             "hit_at_5": {"mean": 0.60}},
        "action_ridge": {"cosine": {"mean": action_cos}, "mse": {"mean": 0.50},
                         "hit_at_5": {"mean": 0.70}},
    }
    bootstrap = {"diff": action_cos - state_cos, "ci95_low": ci_low,
                 "ci95_high": ci_high, "unit": bootstrap_unit}
    return {
        "methods": methods,
        "bootstrap_trajectory": bootstrap,
        "n_test_trajectories": n_test_traj,
        "split": {"train_trajectories": train_ids or ["t1", "t2", "t3"],
                  "test_trajectories": test_ids or ["t4", "t5"]},
        "coverage": {"unseen_action_count": unseen_action, "unseen_tool_count": unseen_tool,
                     "zero_onehot_ratio": zero_onehot, "n_test_rows": n_test_rows},
    }


def _dataset(records, metrics=None, meta=None) -> dict[str, object]:
    return {
        "records": records,
        "metrics": metrics or {},
        "meta": meta or {"data_source": "test", "synthetic": True},
    }


def _check(report: dict[str, object], check_id: str) -> dict[str, object]:
    for check in report["checks"]:
        if check["id"] == check_id:
            return check
    raise KeyError(check_id)


class TestP8Core(unittest.TestCase):
    def test_valid_dataset_pass_or_warn(self):
        report = gate.evaluate_gate(_dataset(_healthy_records(), _metrics()))
        self.assertIn(report["overall_status"], ("PASS", "WARN"))
        self.assertEqual(report["exit_code"], 0)
        statuses = {c["status"] for c in report["checks"]}
        self.assertNotIn("BLOCK", statuses)
        self.assertNotIn("FAIL", statuses)

    def test_collapsed_vectors_health_not_pass(self):
        rng = np.random.default_rng(2)
        records: list[dict[str, object]] = []
        for ti in range(5):
            for s in range(3):
                st = np.full(6, 0.5) + 1e-7 * rng.normal(size=6)
                nx = np.full(6, 0.5) + 1e-7 * rng.normal(size=6)
                records.append(_rec(f"t{ti}", s, st, nx))
        report = gate.evaluate_gate(_dataset(records, _metrics()))
        for check_id in ("health.state_spread", "health.effective_rank",
                          "health.mean_pairwise_cosine", "health.duplicate_ratio"):
            self.assertIn(_check(report, check_id)["status"], ("WARN", "FAIL"))
        self.assertNotEqual(report["overall_status"], "PASS")

    def test_trajectory_leakage_blocked(self):
        metrics = _metrics(train_ids=["t1", "t2"], test_ids=["t2", "t3"])
        report = gate.evaluate_gate(_dataset(_healthy_records(), metrics))
        self.assertEqual(_check(report, "data.split_no_leakage")["status"], "BLOCK")
        self.assertEqual(report["overall_status"], "BLOCKED")
        self.assertEqual(report["exit_code"], 2)

    def test_missing_required_field_blocked(self):
        records = _healthy_records()
        records[0]["next_state"] = None
        report = gate.evaluate_gate(_dataset(records, _metrics()))
        self.assertEqual(_check(report, "data.required_fields")["status"], "BLOCK")
        self.assertEqual(report["overall_status"], "BLOCKED")
        self.assertEqual(report["exit_code"], 2)

    def test_unseen_action_warn(self):
        metrics = _metrics(unseen_action=4, n_test_rows=6)
        report = gate.evaluate_gate(_dataset(_healthy_records(), metrics))
        self.assertEqual(_check(report, "coverage.unseen_action")["status"], "WARN")
        self.assertEqual(report["overall_status"], "WARN")
        self.assertEqual(report["exit_code"], 0)

    def test_ci_not_significant_inconclusive(self):
        metrics = _metrics(ci_low=-0.03, ci_high=0.04)
        report = gate.evaluate_gate(_dataset(_healthy_records(), metrics))
        self.assertEqual(_check(report, "prediction.action_vs_state_gain")["status"],
                         "INCONCLUSIVE")
        self.assertEqual(report["overall_status"], "WARN")
        self.assertEqual(report["exit_code"], 0)

    def test_metrics_absent_prediction_skipped(self):
        report = gate.evaluate_gate(_dataset(_healthy_records()))
        for check_id in ("prediction.baselines_present", "prediction.main_metrics_finite",
                         "prediction.action_vs_state_gain", "prediction.neural_optional",
                         "prediction.sigreg_reference"):
            self.assertEqual(_check(report, check_id)["status"], "SKIP")
        json.dumps(report, ensure_ascii=False)  # serializable

    def test_config_override_thresholds(self):
        report = gate.evaluate_gate(_dataset(_healthy_records(), _metrics()),
                                    {"min_rows": 1000})
        self.assertEqual(_check(report, "data.sample_size")["status"], "BLOCK")
        self.assertEqual(report["config_used"]["min_rows"], 1000)

    def test_exit_codes_pass_fail_blocked(self):
        # PASS
        ok = gate.evaluate_gate(_dataset(_healthy_records(), _metrics()))
        self.assertEqual(ok["exit_code"], 0)
        # FAIL: action-conditioned worse, CI entirely below zero.
        fail_metrics = _metrics(state_cos=0.30, action_cos=0.20,
                                 ci_low=-0.12, ci_high=-0.02)
        fail = gate.evaluate_gate(_dataset(_healthy_records(), fail_metrics))
        self.assertEqual(_check(fail, "prediction.action_vs_state_gain")["status"], "FAIL")
        self.assertEqual(fail["overall_status"], "FAIL")
        self.assertEqual(fail["exit_code"], 1)
        # BLOCKED: split leakage.
        leak_metrics = _metrics(train_ids=["t1", "t2"], test_ids=["t2", "t3"])
        blocked = gate.evaluate_gate(_dataset(_healthy_records(), leak_metrics))
        self.assertEqual(blocked["overall_status"], "BLOCKED")
        self.assertEqual(blocked["exit_code"], 2)

    def test_row_level_bootstrap_not_accepted(self):
        metrics = _metrics(bootstrap_unit="row_auxiliary")
        report = gate.evaluate_gate(_dataset(_healthy_records(), metrics))
        self.assertEqual(_check(report, "prediction.action_vs_state_gain")["status"],
                         "INCONCLUSIVE")


class TestP8Cli(unittest.TestCase):
    def test_cli_writes_json_md_with_required_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            code = p8.main(["--fixture", "--tag", "test_cli", "--out-dir", str(out)])
            self.assertEqual(code, 0)
            json_files = list(out.glob("p8_gate_test_cli_*.json"))
            md_files = list(out.glob("p8_gate_test_cli_*.md"))
            self.assertEqual(len(json_files), 1)
            self.assertEqual(len(md_files), 1)
            payload = json.loads(json_files[0].read_text(encoding="utf-8"))
            for key in ("overall_status", "exit_code", "checks", "meta", "config_used",
                        "threshold_note"):
                self.assertIn(key, payload)
            self.assertTrue(payload["meta"]["synthetic"])
            self.assertEqual(payload["meta"]["data_source"], "built_in_fixture")
            required_check_keys = ("id", "name", "status", "severity", "measured",
                                   "threshold", "evidence", "remediation")
            for check in payload["checks"]:
                for key in required_check_keys:
                    self.assertIn(key, check)
            md = md_files[0].read_text(encoding="utf-8")
            self.assertIn("占位", md)
            self.assertIn("BLOCK", md)

    def test_cli_missing_data_flag_errors(self):
        with self.assertRaises(SystemExit):
            p8.main(["--out-dir", str(Path(tempfile.mkdtemp()))])


if __name__ == "__main__":
    unittest.main()
