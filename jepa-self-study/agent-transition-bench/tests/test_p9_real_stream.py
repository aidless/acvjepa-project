"""P9 real-stream gate tests: parsing, roles, leakage blockers, PASS/WARN/FAIL
statuses, CLI artifacts and synthetic marker."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from atb import p9_real_stream as prs


class TestParseStream(unittest.TestCase):
    def test_parses_aliases_and_actions(self):
        rows = [
            {"stream": "source_train", "session_id": "s1", "step": 0,
             "env_id": "e1", "state": [0.1, 0.2], "next_state": [0.2, 0.3],
             "action": {"name": "search", "tool": "web"}},
            {"role": "source_cal", "trajectory_id": "c1", "t": 1,
             "environment_id": "e1", "observation": [0.3, 0.4],
             "state_after": [0.4, 0.5], "action": "click"},
        ]
        parsed = prs.parse_stream(rows)
        self.assertEqual(parsed["n_records"], 2)
        self.assertEqual(parsed["n_dropped"], 0)
        self.assertEqual(parsed["vector_dims"], [2])
        self.assertEqual(parsed["records"][0]["role"], "source_train")
        self.assertEqual(parsed["records"][0]["action"], "search::web")
        self.assertEqual(parsed["records"][1]["role"], "source_cal")
        self.assertEqual(parsed["records"][1]["action"], "click")

    def test_bad_rows_recorded_with_reasons(self):
        rows = [
            "{bad json",
            {"stream": "unknown", "trajectory_id": "s", "step": 0,
             "environment_id": "e", "state": [1.0], "next_state": [1.0], "action": "a"},
            {"stream": "source_train", "trajectory_id": "s", "step": 0,
             "environment_id": "e", "state": [1.0], "next_state": [1.0, 2.0], "action": "a"},
            {"stream": "source_train", "trajectory_id": "s", "step": 0,
             "environment_id": "e", "state": [1.0], "next_state": [1.0]},
        ]
        parsed = prs.parse_stream(rows)
        reasons = [d["reason"] for d in parsed["dropped"]]
        self.assertEqual(parsed["n_records"], 0)
        self.assertIn("invalid_json", reasons)
        self.assertIn("invalid_role", reasons)
        self.assertIn("dimension_mismatch", reasons)
        self.assertIn("missing_action", reasons)


class TestGateStatuses(unittest.TestCase):
    def setUp(self):
        self.parsed = prs.build_fixture_stream()
        self.report = prs.evaluate_gate(self.parsed, data_source="fixture", synthetic=True)

    def test_fixture_passes(self):
        self.assertEqual(self.report["overall_status"], "PASS")
        self.assertEqual(self.report["exit_code"], 0)
        self.assertTrue(self.report["meta"]["synthetic"])
        self.assertFalse(self.report["meta"]["closed_loop"])
        ids = {c["id"]: c["status"] for c in self.report["checks"]}
        self.assertEqual(ids["eval.ttt_improvement"], "PASS")
        self.assertEqual(ids["eval.ood_separation"], "PASS")
        self.assertEqual(ids["eval.target_eval_adaptation"], "PASS")
        self.assertGreater(self.report["metrics"]["ood"]["auroc"], 0.9)
        self.assertLess(self.report["metrics"]["ttt_stream"]["ttt_mse_tail"],
                        self.report["metrics"]["ttt_stream"]["frozen_mse_tail"])

    def test_trajectory_leakage_blocks(self):
        parsed = prs.build_fixture_stream()
        target_train_traj = parsed["records"][0]["trajectory_id"]
        for rec in parsed["records"]:
            if rec["role"] == "target_eval":
                rec["trajectory_id"] = target_train_traj
                break
        rep = prs.evaluate_gate(parsed)
        self.assertEqual(rep["overall_status"], "BLOCKED")
        status = {c["id"]: c["status"] for c in rep["checks"]}
        self.assertEqual(status["data.split_leakage"], "BLOCK")
        self.assertEqual(status["eval.ttt_improvement"], "SKIP")
        self.assertEqual(rep["exit_code"], 2)

    def test_duplicate_blocks(self):
        parsed = prs.build_fixture_stream()
        first = dict(parsed["records"][0])
        parsed["records"].append(first)
        rep = prs.evaluate_gate(parsed)
        self.assertEqual(rep["overall_status"], "BLOCKED")
        status = {c["id"]: c["status"] for c in rep["checks"]}
        self.assertEqual(status["data.duplicate_step_keys"], "BLOCK")

    def test_missing_role_blocks(self):
        parsed = prs.build_fixture_stream()
        parsed["records"] = [r for r in parsed["records"] if r["role"] != "source_cal"]
        rep = prs.evaluate_gate(parsed)
        self.assertEqual(rep["overall_status"], "BLOCKED")
        status = {c["id"]: c["status"] for c in rep["checks"]}
        self.assertEqual(status["data.roles"], "BLOCK")

    def test_short_stream_is_inconclusive(self):
        rep = prs.evaluate_gate(self.parsed, {"warmup": 1000})
        status = {c["id"]: c["status"] for c in rep["checks"]}
        self.assertEqual(status["eval.ttt_improvement"], "INCONCLUSIVE")
        self.assertIn(rep["overall_status"], ("WARN", "FAIL"))
        self.assertEqual(rep["exit_code"], 0)

    def test_unseen_action_warns(self):
        parsed = prs.build_fixture_stream()
        for rec in parsed["records"]:
            if rec["role"] == "target_eval":
                rec["action"] = "never_seen_action"
        rep = prs.evaluate_gate(parsed)
        status = {c["id"]: c["status"] for c in rep["checks"]}
        self.assertEqual(status["data.unseen_actions"], "WARN")
        self.assertEqual(rep["overall_status"], "WARN")
        self.assertEqual(rep["exit_code"], 0)

    def test_ood_threshold_can_fail(self):
        rep = prs.evaluate_gate(self.parsed, {"min_ood_auroc": 1.01})
        status = {c["id"]: c["status"] for c in rep["checks"]}
        self.assertEqual(status["eval.ood_separation"], "FAIL")
        self.assertEqual(rep["overall_status"], "FAIL")
        self.assertEqual(rep["exit_code"], 1)


class TestCLI(unittest.TestCase):
    def test_cli_fixture_writes_json_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = prs.main(["--fixture", "--out-dir", str(out)])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p9_real_stream_gate_fixture_*.json"))
            mds = list(out.glob("p9_real_stream_gate_fixture_*.md"))
            self.assertEqual(len(jsons), 1)
            self.assertEqual(len(mds), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertTrue(report["meta"]["synthetic"])
            self.assertEqual(report["overall_status"], "PASS")
            self.assertEqual(report["exit_code"], 0)
            md = mds[0].read_text(encoding="utf-8")
            self.assertIn("P9 真实迁移流门禁", md)
            self.assertIn("合成 fixture", md)


    def test_cli_data_path_marks_input_not_synthetic(self):
        parsed = prs.build_fixture_stream()
        rows = []
        for r in parsed["records"]:
            rows.append({
                "stream": r["role"], "trajectory_id": r["trajectory_id"],
                "environment_id": r["environment_id"], "step": r["step"],
                "action": r["action"], "state": r["state"].tolist(),
                "next_state": r["next_state"].tolist(),
            })
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_path = tmp_path / "stream.jsonl"
            data_path.write_text(
                "\n".join(json.dumps(x) for x in rows), encoding="utf-8"
            )
            out = tmp_path / "out"
            rc = prs.main(["--data", str(data_path), "--out-dir", str(out)])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p9_real_stream_gate_input_*.json"))
            self.assertEqual(len(jsons), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertFalse(report["meta"]["synthetic"])
            self.assertEqual(report["overall_status"], "PASS")


class TestLOEOCalibration(unittest.TestCase):
    def _rep(self, cfg):
        return prs.evaluate_gate(prs.build_fixture_stream(), cfg)

    def test_loeo_raises_threshold_and_keeps_auroc(self):
        pooled = self._rep({})
        loeo = self._rep({"calibration": "loeo"})
        status = {c["id"]: c["status"] for c in loeo["checks"]}
        self.assertEqual(status["data.calibration"], "PASS")
        po, lo = pooled["metrics"]["ood"], loeo["metrics"]["ood"]
        self.assertEqual(po["threshold_source"], "pooled_source_cal")
        self.assertEqual(lo["threshold_source"], "leave_one_env_out")
        self.assertAlmostEqual(lo["pooled_threshold_p95"],
                               po["threshold_p95_source"], places=12)
        self.assertGreater(lo["threshold_p95_source"],
                           po["threshold_p95_source"])
        # threshold choice must not change separability (AUROC)
        self.assertAlmostEqual(lo["auroc"], po["auroc"], places=12)
        self.assertLessEqual(lo["source_flag_rate"], po["source_flag_rate"])
        self.assertEqual(lo["loeo"]["n_residuals"], 40)
        self.assertEqual(sorted(lo["loeo"]["per_environment"]),
                         ["src-env-0", "src-env-1"])
        self.assertEqual(loeo["exit_code"], 0)

    def test_loeo_requires_two_source_environments(self):
        parsed = prs.build_fixture_stream()
        for rec in parsed["records"]:
            if rec["role"] == "source_cal":
                rec["environment_id"] = "src-env-0"
        rep = prs.evaluate_gate(parsed, {"calibration": "loeo"})
        status = {c["id"]: c["status"] for c in rep["checks"]}
        self.assertEqual(status["data.calibration"], "BLOCK")
        self.assertEqual(rep["overall_status"], "BLOCKED")
        self.assertEqual(rep["exit_code"], 2)
        self.assertNotIn("ood", rep["metrics"])

    def test_invalid_calibration_mode_blocks(self):
        rep = self._rep({"calibration": "bogus"})
        status = {c["id"]: c["status"] for c in rep["checks"]}
        self.assertEqual(status["data.calibration"], "BLOCK")
        self.assertEqual(rep["exit_code"], 2)

    def test_cli_calibration_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc = prs.main(["--fixture", "--calibration", "loeo",
                           "--out-dir", str(out)])
            self.assertEqual(rc, 0)
            jsons = list(out.glob("p9_real_stream_gate_fixture_*.json"))
            self.assertEqual(len(jsons), 1)
            report = json.loads(jsons[0].read_text(encoding="utf-8"))
            self.assertEqual(report["config"]["calibration"], "loeo")
            self.assertEqual(report["metrics"]["ood"]["threshold_source"],
                             "leave_one_env_out")
            md = list(out.glob("p9_real_stream_gate_fixture_*.md"))[0].read_text(
                encoding="utf-8")
            self.assertIn("leave_one_env_out", md)
            self.assertIn("--calibration loeo", md)


if __name__ == "__main__":
    unittest.main()
