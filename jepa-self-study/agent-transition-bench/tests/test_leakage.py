"""Leakage detection tests: source-side future fields must be caught."""

from __future__ import annotations

import unittest

from atb.data import scan_leakage, load_jsonl
from pathlib import Path
import json
import tempfile


class TestLeakageScan(unittest.TestCase):
    def test_detects_future_fields(self):
        keys = ["state", "history", "state_after", "tool_result", "result_score",
                "next_state", "future_plan"]
        findings = scan_leakage(keys)
        leaked = {f["key"] for f in findings}
        self.assertIn("state_after", leaked)
        self.assertIn("tool_result", leaked)
        self.assertIn("result_score", leaked)
        self.assertIn("next_state", leaked)
        self.assertIn("future_plan", leaked)
        # Clean keys must not match.
        self.assertNotIn("state", leaked)
        self.assertNotIn("history", leaked)

    def test_jsonl_raises_on_strict_leak(self):
        row = {
            "group_id": "g1", "timestamp": "2026-12-27T10:00:00+08:00",
            "source": [0.1, 0.2],
            "target": [0.3, 0.4],
            "action": {"tool_result": "leaked-future-observation"},
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "leak.jsonl"
            p.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_jsonl(p, strict_leak=True)
            # Lenient mode: still parses, does not raise.
            loaded = load_jsonl(p, strict_leak=False)
            self.assertEqual(loaded["X"].shape, (1, 2))


if __name__ == "__main__":
    unittest.main()
