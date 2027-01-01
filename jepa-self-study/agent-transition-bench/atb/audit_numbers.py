"""Evidence-ledger audit: re-compute documented headline numbers from JSON.

The ledger ``evidence_ledger.json`` binds each number quoted in the project
status / handoff notes to the shipped report JSON it came from (file + JSON
pointer + expected rounded value + tolerance). Running this module is a
fail-closed check that those numbers still match the on-disk artifacts.

Each referenced report must also declare ``synthetic=true`` (report_meta or
meta) and must not claim a closed loop, so the audit covers the
synthetic/real boundary as well as the digits. Any missing file, missing
pointer, non-synthetic report or out-of-tolerance value is a failure and the
CLI exits 1. Nothing is written unless ``--json-out`` is given.

This is audit tooling only: it does not re-run any experiment and does not
replace the experiments' own tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

DEFAULT_OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
DEFAULT_LEDGER = Path(__file__).resolve().parent / "evidence_ledger.json"


def lookup_pointer(doc: Any, pointer: str) -> Any:
    """Resolve a JSON pointer (RFC 6901 subset; no array slices)."""
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError(f"not a JSON pointer: {pointer!r}")
    cur = doc
    for raw in pointer.lstrip("/").split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            try:
                idx = int(token)
            except ValueError as exc:
                raise KeyError(token) from exc
            if idx < 0 or idx >= len(cur):
                raise KeyError(token)
            cur = cur[idx]
        elif isinstance(cur, dict):
            if token not in cur:
                raise KeyError(token)
            cur = cur[token]
        else:
            raise KeyError(token)
    return cur


def _synthetic_flag(doc: dict[str, Any]) -> Optional[bool]:
    meta = doc.get("report_meta")
    if isinstance(meta, dict) and "synthetic" in meta:
        return meta["synthetic"]
    meta = doc.get("meta")
    if isinstance(meta, dict) and "synthetic" in meta:
        return meta["synthetic"]
    return None


def _closed_loop_flag(doc: dict[str, Any]) -> Optional[bool]:
    cfg = doc.get("config")
    if isinstance(cfg, dict) and "closed_loop" in cfg:
        return cfg["closed_loop"]
    meta = doc.get("meta")
    if isinstance(meta, dict) and "closed_loop" in meta:
        return meta["closed_loop"]
    return None


def load_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
    entries = raw["entries"]
    ids = [e["id"] for e in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ledger ids")
    return entries


def audit(outputs_dir: Path, ledger_path: Path = DEFAULT_LEDGER) -> dict[str, Any]:
    entries = load_ledger(ledger_path)
    outputs_dir = Path(outputs_dir)
    cache: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    for entry in entries:
        name = entry["file"]
        res: dict[str, Any] = {
            "id": entry["id"], "file": name, "pointer": entry["pointer"],
            "expected": entry["expected"], "ok": False, "reasons": [],
        }
        path = outputs_dir / name
        if not path.exists():
            res["reasons"].append("missing_file")
            results.append(res)
            continue
        if name not in cache:
            cache[name] = json.loads(path.read_text(encoding="utf-8"))
        doc = cache[name]
        syn = _synthetic_flag(doc)
        res["synthetic"] = syn
        if syn is not True:
            res["reasons"].append("synthetic_not_true")
        cl = _closed_loop_flag(doc)
        res["closed_loop"] = cl
        if cl is True:
            res["reasons"].append("closed_loop_not_false")
        try:
            actual = lookup_pointer(doc, entry["pointer"])
        except (KeyError, ValueError):
            res["reasons"].append("pointer_missing")
            results.append(res)
            continue
        res["actual"] = actual
        try:
            ok_value = abs(float(actual) - float(entry["expected"])) <= float(entry["tol"])
        except (TypeError, ValueError):
            ok_value = False
        res["value_ok"] = ok_value
        if not ok_value:
            res["reasons"].append("value_out_of_tolerance")
        if not res["reasons"]:
            res["ok"] = True
        results.append(res)
    n_pass = sum(1 for r in results if r["ok"])
    return {
        "ledger": str(ledger_path),
        "outputs_dir": str(outputs_dir),
        "n_entries": len(results),
        "n_pass": n_pass,
        "n_fail": len(results) - n_pass,
        "pass": n_pass == len(results),
        "results": results,
    }


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Audit documented numbers against shipped JSON reports")
    p.add_argument("--outputs", type=Path, default=DEFAULT_OUTPUTS)
    p.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args(argv)
    report = audit(args.outputs, args.ledger)
    print(json.dumps({
        "ledger": report["ledger"],
        "outputs_dir": report["outputs_dir"],
        "n_entries": report["n_entries"],
        "n_pass": report["n_pass"],
        "n_fail": report["n_fail"],
        "pass": report["pass"],
    }, ensure_ascii=False, indent=2))
    for r in report["results"]:
        if not r["ok"]:
            print("FAIL", r["id"], r["file"], r["pointer"], r.get("actual"),
                  "expected", r["expected"], r["reasons"])
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
