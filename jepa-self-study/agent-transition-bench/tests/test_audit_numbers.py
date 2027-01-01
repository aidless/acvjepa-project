"""Audit-numbers tests: shipped ledger passes; tampering and boundary violations fail."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from atb import audit_numbers as audit


def _write_ledger(path: Path, entries: list[dict]) -> None:
    path.write_text(json.dumps({"version": 1, "entries": entries}), encoding="utf-8")


def _doc(path: Path, body: dict) -> None:
    path.write_text(json.dumps(body), encoding="utf-8")


class TestAuditNumbers(unittest.TestCase):
    def test_shipped_ledger_all_pass(self):
        rep = audit.audit(audit.DEFAULT_OUTPUTS, audit.DEFAULT_LEDGER)
        self.assertEqual(rep["n_entries"], 95)
        self.assertEqual(rep["n_fail"], 0, [r for r in rep["results"] if not r["ok"]])
        self.assertTrue(rep["pass"])
        for r in rep["results"]:
            self.assertIs(r["synthetic"], True, r["id"])
            self.assertIsNot(r["closed_loop"], True, r["id"])

    def test_tampered_value_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _doc(root / "r.json", {"report_meta": {"synthetic": True}, "x": 1.0})
            _write_ledger(root / "ledger.json", [{
                "id": "tampered", "file": "r.json", "pointer": "/x",
                "expected": 1.5, "tol": 0.01,
            }])
            rep = audit.audit(root, root / "ledger.json")
            self.assertFalse(rep["pass"])
            r = rep["results"][0]
            self.assertIn("value_out_of_tolerance", r["reasons"])
            self.assertEqual(r["actual"], 1.0)

    def test_missing_file_pointer_and_boundary_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _doc(root / "nosyn.json", {"x": 1.0})
            _doc(root / "closed.json", {
                "report_meta": {"synthetic": True},
                "config": {"closed_loop": True}, "x": 1.0,
            })
            _doc(root / "ok.json", {"report_meta": {"synthetic": True}, "x": 1.0})
            entries = [
                {"id": "missing", "file": "nope.json", "pointer": "/x", "expected": 1.0, "tol": 0.0},
                {"id": "nosyn", "file": "nosyn.json", "pointer": "/x", "expected": 1.0, "tol": 0.0},
                {"id": "closed", "file": "closed.json", "pointer": "/x", "expected": 1.0, "tol": 0.0},
                {"id": "badptr", "file": "ok.json", "pointer": "/y/z", "expected": 1.0, "tol": 0.0},
            ]
            _write_ledger(root / "ledger.json", entries)
            rep = audit.audit(root, root / "ledger.json")
            reasons = {r["id"]: r["reasons"] for r in rep["results"]}
            self.assertEqual(reasons["missing"], ["missing_file"])
            self.assertIn("synthetic_not_true", reasons["nosyn"])
            self.assertIn("closed_loop_not_false", reasons["closed"])
            self.assertIn("pointer_missing", reasons["badptr"])
            self.assertEqual(rep["n_pass"], 0)

    def test_cli_exit_codes_and_json_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _doc(root / "r.json", {"report_meta": {"synthetic": True}, "x": 2.0})
            _write_ledger(root / "pass.json", [{
                "id": "p", "file": "r.json", "pointer": "/x",
                "expected": 2.0, "tol": 0.0,
            }])
            _write_ledger(root / "fail.json", [{
                "id": "f", "file": "r.json", "pointer": "/x",
                "expected": 3.0, "tol": 0.0,
            }])
            out = root / "audit.json"
            rc = audit.main(["--outputs", str(root), "--ledger", str(root / "pass.json"),
                             "--json-out", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(out.read_text(encoding="utf-8"))["pass"])
            rc = audit.main(["--outputs", str(root), "--ledger", str(root / "fail.json"),
                             "--json-out", str(out)])
            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["n_fail"], 1)


if __name__ == "__main__":
    unittest.main()
