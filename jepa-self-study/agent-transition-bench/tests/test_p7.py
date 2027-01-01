"""P7 tests: schema validation, leakage-safe splits, unseen action markers,
determinism, bad-line handling, label-only statistics, and CLI artifacts.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atb import baselines
from atb import p7_real_trajectory as p7


def _row(traj: str, step: int, state, nxt, action="search", tool="web",
         success=True, reward=0.3, **extra) -> dict[str, object]:
    row: dict[str, object] = {
        "trajectory_id": traj,
        "step": step,
        "timestamp": f"2026-12-27T09:{10 + step:02d}:00Z",
        "state_vector": list(state),
        "next_state_vector": list(nxt),
        "action": action,
        "tool": tool,
        "success": success,
        "reward": reward,
    }
    row.update(extra)
    return row


class TestP7Parsing(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.state = self.rng.normal(size=4)
        self.nxt = self.rng.normal(size=4)

    def test_fixture_valid_parses(self):
        parsed = p7.parse_records(p7._build_fixture())
        self.assertGreaterEqual(len(parsed["records"]), 4)
        self.assertEqual(parsed["vector_dim"], 4)
        reasons = parsed["dropped_by_reason"]
        self.assertIn("bad_json", reasons)
        self.assertIn("missing_next_vector", reasons)
        self.assertIn("dimension_mismatch", reasons)
        # Every dropped entry carries a stable reason and detail.
        for entry in parsed["dropped"]:
            self.assertTrue(entry["reason"])
            self.assertTrue(entry["detail"])

    def test_missing_required_field_dropped(self):
        rows = [
            {"step": 0, "state_vector": list(self.state),
             "next_state_vector": list(self.nxt)},  # no trajectory id
            {"trajectory_id": "t2", "step": 0,
             "next_state_vector": list(self.nxt)},  # no state vector
        ]
        parsed = p7.parse_records(rows)
        self.assertEqual(len(parsed["records"]), 0)
        self.assertEqual(parsed["dropped_by_reason"]["missing_trajectory_id"], 1)
        self.assertEqual(parsed["dropped_by_reason"]["missing_state_vector"], 1)

    def test_dimension_mismatch_dropped(self):
        rows = [_row("t1", 0, self.state, np.array([1.0, 2.0, 3.0]))]
        parsed = p7.parse_records(rows)
        self.assertEqual(len(parsed["records"]), 0)
        self.assertIn("dimension_mismatch", parsed["dropped_by_reason"])

    def test_missing_next_vector_dropped(self):
        rows = [{"trajectory_id": "t1", "step": 0,
                 "state_vector": list(self.state), "action": "search"}]
        parsed = p7.parse_records(rows)
        self.assertEqual(len(parsed["records"]), 0)
        self.assertIn("missing_next_vector", parsed["dropped_by_reason"])

    def test_bad_json_recorded_not_crash(self):
        rows = ["{not valid json",
                _row("t1", 0, self.state, self.nxt),
                _row("t2", 0, self.state, self.nxt)]
        parsed = p7.parse_records(rows)
        self.assertEqual(len(parsed["records"]), 2)
        self.assertEqual(parsed["dropped_by_reason"]["bad_json"], 1)

    def test_text_only_observation_rejected(self):
        rows = [{"trajectory_id": "t1", "step": 0,
                 "observation": "plain text observation",
                 "next_observation_vector": list(self.nxt)}]
        parsed = p7.parse_records(rows)
        self.assertEqual(len(parsed["records"]), 0)
        self.assertIn("text_only_no_vector", parsed["dropped_by_reason"])


class TestP7Splits(unittest.TestCase):
    def _rows(self) -> list[dict[str, object]]:
        rng = np.random.default_rng(2)
        rows = []
        for traj in ("a", "b", "c"):
            for step in range(2):
                rows.append(_row(traj, step, rng.normal(size=4), rng.normal(size=4),
                                 action="search" if traj != "c" else "refine",
                                 tool="web" if traj != "c" else "search"))
        return rows

    def test_group_split_no_cross(self):
        records = p7.parse_records(self._rows())["records"]
        train, test, info = p7.split_records(records, "group", 0.34, 5)
        train_ids = {r["trajectory_id"] for r in train}
        test_ids = {r["trajectory_id"] for r in test}
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertFalse(info["trajectories_may_be_split"])

    def test_time_split_orders_rows(self):
        records = p7.parse_records(self._rows())["records"]
        train, test, info = p7.split_records(records, "time", 0.34, 5)
        self.assertTrue(info["trajectories_may_be_split"])
        train_ts = [r["timestamp"] for r in train]
        test_ts = [r["timestamp"] for r in test]
        self.assertLessEqual(max(train_ts), min(test_ts))

    def test_unseen_action_all_zero_and_marker(self):
        train_actions = [{"name": "search", "tool": "web", "relation_type": "query"}]
        test_actions = [{"name": "unknown_action", "tool": "unknown_tool",
                         "relation_type": "query"}]
        feat = baselines.encode_action_feature(test_actions, train_actions)
        # Unseen name/tool blocks are all-zero; seen relation block stays one-hot.
        self.assertTrue(np.all(feat[:, :1] == 0.0))
        self.assertTrue(np.all(feat[:, 1:2] == 0.0))

        records = p7.parse_records(self._rows())["records"]
        train, test, _ = p7.split_records(records, "group", 0.34, 5)
        marks = p7._unseen_marks(test, [r["action"] for r in train])
        self.assertGreaterEqual(marks["test_unseen_action_count"], 0)
        self.assertGreaterEqual(marks["test_unseen_tool_count"], 0)

    def test_deterministic_output(self):
        config = {
            "source": None, "fixture": True, "mode": "group", "test_ratio": 0.34,
            "seeds": (11, 12, 13), "ridge_alpha": 1.0, "knn_k": 5,
            "horizon": 2, "bootstrap": 100,
        }
        first = p7.run_p7(config)
        second = p7.run_p7(config)
        self.assertEqual(first["data_summary"]["dropped_rows"],
                         second["data_summary"]["dropped_rows"])
        for method, vals in first["single_step"].items():
            for metric, stat in vals.items():
                self.assertAlmostEqual(stat["mean"],
                                       second["single_step"][method][metric]["mean"])
                self.assertAlmostEqual(stat["std"],
                                       second["single_step"][method][metric]["std"])


def _base_config(**overrides) -> dict[str, object]:
    cfg: dict[str, object] = {
        "source": None, "fixture": True, "mode": "group", "test_ratio": 0.34,
        "seeds": (11,), "ridge_alpha": 1.0, "knn_k": 5, "horizon": 2, "bootstrap": 50,
        "neural_enabled": False,
        "neural_config": {"z_dim": 6, "hidden": 16, "steps": 60, "batch": 16,
                         "lr": 1e-3, "ema_tau": 0.99, "grad_clip": 1.0},
    }
    cfg.update(overrides)
    return cfg


class TestP7NeuralBridge(unittest.TestCase):
    def test_fixture_neural_enabled_with_finite_metrics(self):
        payload = p7.run_p7(_base_config(neural_enabled=True, seeds=(11, 12)))
        neural = payload["neural"]
        self.assertTrue(neural["enabled"])
        self.assertIsNotNone(neural["metrics"])
        for key in p7.NEURAL_METRIC_KEYS:
            self.assertIn(key, neural["metrics"])
            self.assertTrue(np.isfinite(neural["metrics"][key]["mean"]))
        # Per-seed training entries carry finite metrics, no fabricated zeros.
        for entry in neural["per_seed"]:
            self.assertFalse(entry["skipped"])
            for key in p7.NEURAL_METRIC_KEYS:
                self.assertTrue(np.isfinite(entry["metrics"][key]))

    def test_neural_disabled_by_flag_kept_default(self):
        payload = p7.run_p7(_base_config())
        neural = payload["neural"]
        self.assertFalse(neural["enabled"])
        self.assertEqual(neural["reason_code"], "NEURAL_DISABLED_BY_FLAG")
        self.assertIsNone(neural["metrics"])

    def test_insufficient_rows_skip_neural_without_crash(self):
        rng = np.random.default_rng(3)
        rows = []
        for traj in ("x", "y"):
            rows.append(_row(traj, 0, rng.normal(size=4), rng.normal(size=4)))
        payload = p7.run_p7(_base_config(source=rows, fixture=False, neural_enabled=True))
        neural = payload["neural"]
        self.assertFalse(neural["enabled"])
        self.assertEqual(neural["reason_code"], "INSUFFICIENT_TRAIN_ROWS")
        self.assertIsNone(neural["metrics"])

    def test_dimension_too_small_skips_neural(self):
        rng = np.random.default_rng(4)
        rows = []
        for traj in ("u", "v", "w"):
            for step in range(2):
                rows.append(_row(traj, step, rng.normal(size=1), rng.normal(size=1)))
        payload = p7.run_p7(_base_config(source=rows, fixture=False, neural_enabled=True))
        neural = payload["neural"]
        self.assertFalse(neural["enabled"])
        self.assertEqual(neural["reason_code"], "DIMENSION_TOO_SMALL")
        self.assertIsNone(neural["metrics"])


class TestP7LabelOnly(unittest.TestCase):
    def test_label_only_stats_no_world_model(self):
        rows = [
            {"trajectory_id": "l1", "step": 0, "action": "search", "tool": "web",
             "success": True, "reward": 0.6},
            {"trajectory_id": "l2", "step": 0, "action": "click", "tool": "browser",
             "success": False, "reward": 0.1},
        ]
        config = {
            "source": rows, "fixture": False, "mode": "group", "test_ratio": 0.34,
            "seeds": (11,), "ridge_alpha": 1.0, "knn_k": 5, "horizon": 2,
            "bootstrap": 50,
        }
        payload = p7.run_p7(config)
        self.assertEqual(payload["single_step"], {})
        self.assertFalse(payload["label_stats"]["label_only_world_model_trained"])
        self.assertIsNotNone(payload["label_stats"]["success_rate"])
        self.assertEqual(payload["config"]["world_model_trained"], False)
        self.assertEqual(payload["neural"]["reason_code"], "LABEL_ONLY_NO_VECTOR")
        self.assertIsNone(payload["neural"]["metrics"])

    def test_label_only_md_renders_without_crash(self):
        rows = [
            {"trajectory_id": "l1", "step": 0, "action": "search", "tool": "web",
             "success": True, "reward": 0.6},
            {"trajectory_id": "l2", "step": 0, "action": "click", "tool": "browser",
             "success": False, "reward": 0.1},
        ]
        config = {
            "source": rows, "fixture": False, "mode": "group", "test_ratio": 0.34,
            "seeds": (11,), "ridge_alpha": 1.0, "knn_k": 5, "horizon": 2,
            "bootstrap": 50,
        }
        payload = p7.run_p7(config)
        md = p7._render_md(payload)
        self.assertIsInstance(md, str)
        self.assertIn("P7", md)
        self.assertIn("未见类别计数", md)

    def test_missing_vector_error_when_nothing_usable(self):
        rows = [{"trajectory_id": "x", "step": 0}]
        config = {
            "source": rows, "fixture": False, "mode": "group", "test_ratio": 0.34,
            "seeds": (11,), "ridge_alpha": 1.0, "knn_k": 5, "horizon": 2,
            "bootstrap": 50,
        }
        with self.assertRaises(p7.MissingVectorError) as ctx:
            p7.run_p7(config)
        self.assertEqual(ctx.exception.code, "NO_PRECOMPUTED_VECTOR")


class TestP7CliArtifact(unittest.TestCase):
    def test_cli_writes_json_md_with_required_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            paths = p7.main(["--fixture", "--mode", "group", "--tag", "test_cli",
                             "--out-dir", str(out)])
            self.assertTrue(paths["json"].exists())
            self.assertTrue(paths["md"].exists())
            payload = json.loads(paths["json"].read_text(encoding="utf-8"))
            meta = payload["report_meta"]
            self.assertFalse(meta["closed_loop"])
            self.assertTrue(meta["teacher_forced"])
            self.assertEqual(meta["data_source"], "built_in_fixture")
            self.assertTrue(meta["synthetic"])
            for key in ("data_summary", "single_step", "rollout_curve", "label_stats",
                        "neural", "boundary_notes"):
                self.assertIn(key, payload)
            self.assertIn("reason_code", payload["neural"])
            md = paths["md"].read_text(encoding="utf-8")
            self.assertIn("内置夹具实验", md)


if __name__ == "__main__":
    unittest.main()
