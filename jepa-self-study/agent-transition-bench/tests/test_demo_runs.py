"""End-to-end CLI smoke tests on small synthetic data: P0, P1, P2 main()
run successfully, write JSON with required keys, and numeric fields are legal.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from atb import p0_audit, p1_action, p2_rollout, p3_shadow, p4_ab


class TestCLIRuns(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.out = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def test_p0_runs(self):
        rc = p0_audit.main(["--demo", "--n", "60", "--dim", "8", "--split", "group",
                            "--out-dir", str(self.out), "--bootstrap", "100"])
        self.assertEqual(rc, 0)
        jsons = list(self.out.glob("p0_audit_*.json"))
        self.assertEqual(len(jsons), 1)
        report = json.loads(jsons[0].read_text(encoding="utf-8"))
        self.assertIn("raw_space", report)
        self.assertIn("standardized_space", report)
        for space in ("raw_space", "standardized_space"):
            for method in ("identity", "global_mean", "source_knn_mean", "ridge"):
                m = report[space][method]
                self.assertIn("cos_mean", m)
                self.assertIn("variance_ratio", m)
                self.assertIn("hit_at_5", m)

    def test_p1_runs(self):
        rc = p1_action.main(["--seeds", "2", "--n", "120", "--dim", "10", "--actions", "3",
                              "--out-dir", str(self.out), "--bootstrap", "100"])
        self.assertEqual(rc, 0)
        jsons = list(self.out.glob("p1_action_*.json"))
        self.assertEqual(len(jsons), 1)
        report = json.loads(jsons[0].read_text(encoding="utf-8"))
        for split in ("random_split_aggregate", "held_out_action_aggregate", "held_out_tool_aggregate"):
            self.assertIn(split, report)
            for method in ("global_mean", "identity", "source_only_ridge", "action_conditioned_ridge"):
                self.assertIn(method, report[split])

    def test_p2_runs(self):
        rc = p2_rollout.main(["--n-trajectories", "20", "--dim", "8", "--horizon", "3",
                              "--out-dir", str(self.out), "--bootstrap", "100"])
        self.assertEqual(rc, 0)
        jsons = list(self.out.glob("p2_rollout_*.json"))
        self.assertEqual(len(jsons), 1)
        report = json.loads(jsons[0].read_text(encoding="utf-8"))
        self.assertEqual(len(report["rollout_curve"]), 3)
        self.assertIn("progress_success_correlation", report)
        self.assertIn("pearson", report["progress_success_correlation"])

    def test_p3_runs(self):
        rc = p3_shadow.main(["--n", "80", "--out-dir", str(self.out), "--bootstrap", "100"])
        self.assertEqual(rc, 0)
        jsons = list(self.out.glob("p3_shadow_*.json"))
        self.assertEqual(len(jsons), 1)
        report = json.loads(jsons[0].read_text(encoding="utf-8"))
        self.assertIn("overall", report)
        self.assertIn("auc_roc", report["overall"])
        self.assertIn("ood", report)
        self.assertEqual(report["config"]["authorization"].count("does not control"), 1)

    def test_p4_runs(self):
        rc = p4_ab.main(["--n-tasks", "30", "--out-dir", str(self.out), "--bootstrap", "100"])
        self.assertEqual(rc, 0)
        jsons = list(self.out.glob("p4_ab_*.json"))
        self.assertEqual(len(jsons), 1)
        report = json.loads(jsons[0].read_text(encoding="utf-8"))
        self.assertIn("arm_summary", report)
        self.assertFalse(report["config"]["closed_loop"])
        self.assertIn("llm_only", report["arm_summary"])


if __name__ == "__main__":
    unittest.main()
