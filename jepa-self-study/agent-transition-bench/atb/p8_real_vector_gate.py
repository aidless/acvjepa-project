"""P8 CLI: real vector evaluation gate (offline, NumPy-only).

Consumes P7 JSONL records and/or a P7 / P5 / P6 metrics JSON, runs the core
checks in :mod:`atb.real_vector_gate`, and writes ``gate.json`` + ``gate.md``.

Exit codes match the report: PASS=0, WARN=0, FAIL=1, BLOCKED=2. The built-in
fixture is synthetic and must not be reported as real trajectory results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import p7_real_trajectory as p7
from . import real_vector_gate as gate
from . import reporting


def build_fixture_dataset() -> dict[str, Any]:
    """Synthetic fixture: healthy vectors, present baselines, trajectory CI.

    Marked ``data_source="built_in_fixture"`` / ``synthetic=True``; it validates
    the gate pipeline only and does not represent a real Agent evaluation.
    """
    rng = np.random.default_rng(0)
    records: list[dict[str, Any]] = []
    trajs = ["fx_a", "fx_b", "fx_c", "fx_d", "fx_e", "fx_f"]
    actions = [("search", "web"), ("click", "browser"), ("refine", "search"),
               ("scroll", "browser"), ("search", "web"), ("click", "browser")]
    for ti, traj in enumerate(trajs):
        for step in range(3):
            state = rng.normal(size=6)
            nxt = state + 0.2 * rng.normal(size=6)
            records.append({
                "trajectory_id": traj,
                "step": step,
                "timestamp": f"2026-12-27T09:{ti:02d}:{step:02d}Z",
                "state": state,
                "next_state": nxt,
                "action": {"name": actions[ti][0], "tool": actions[ti][1],
                           "relation_type": "query"},
                "success": True,
                "reward": 0.5,
            })
    train_ids, test_ids = trajs[:4], trajs[4:]
    methods = {
        "global_mean": {"cosine": {"mean": 0.10}, "mse": {"mean": 0.80},
                       "hit_at_5": {"mean": 0.50}},
        "identity": {"cosine": {"mean": 0.05}, "mse": {"mean": 0.90},
                     "hit_at_5": {"mean": 0.40}},
        "state_only_ridge": {"cosine": {"mean": 0.22}, "mse": {"mean": 0.60},
                             "hit_at_5": {"mean": 0.60}},
        "action_ridge": {"cosine": {"mean": 0.38}, "mse": {"mean": 0.50},
                         "hit_at_5": {"mean": 0.70}},
    }
    bootstrap = {"diff": 0.16, "ci95_low": 0.05, "ci95_high": 0.27,
                 "unit": "trajectory"}
    metrics = {
        "methods": methods,
        "bootstrap_trajectory": bootstrap,
        "n_test_trajectories": len(test_ids),
        "split": {"train_trajectories": train_ids, "test_trajectories": test_ids},
        "coverage": {"unseen_action_count": 0, "unseen_tool_count": 0,
                     "zero_onehot_ratio": 0.0, "n_test_rows": 6},
    }
    return {
        "records": records,
        "metrics": metrics,
        "meta": {"data_source": "built_in_fixture", "synthetic": True,
                 "experiment_kind": "real_vector_gate_fixture"},
    }


# --------------------------------------------------------------------------- #
# Input adapters
# --------------------------------------------------------------------------- #

def _load_records(data_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    suffix = data_path.suffix.lower()
    if suffix == ".npz":
        with np.load(data_path, allow_pickle=False) as data:
            x, y = data["X"], data["Y"]
            groups = data["groups"] if "groups" in data else None
        records: list[dict[str, Any]] = []
        for i in range(len(x)):
            records.append({
                "trajectory_id": str(groups[i]) if groups is not None else f"traj_{i}",
                "step": i,
                "state": np.asarray(x[i], dtype=float),
                "next_state": np.asarray(y[i], dtype=float),
            })
        return records, []
    parsed = p7.parse_records(data_path)
    return parsed["records"], parsed["dropped"]


def _adapt_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    methods = payload.get("single_step")
    if methods is None and isinstance(payload.get("aggregate"), dict):
        first = next(iter(payload["aggregate"].values()), {})
        methods = first.get("mean")
    methods = methods or {}

    unseen = payload.get("data_summary", {}).get("unseen", {})
    n_test_rows = payload.get("data_summary", {}).get("n_test_rows")
    coverage = {
        "unseen_action_count": unseen.get("test_unseen_action_count"),
        "unseen_tool_count": unseen.get("test_unseen_tool_count"),
        "zero_onehot_ratio": None,
        "n_test_rows": n_test_rows,
    }
    return {
        "methods": methods,
        "bootstrap_trajectory": payload.get("bootstrap_trajectory"),
        "n_test_trajectories": payload.get("config", {}).get("n_test_trajectories"),
        "split": payload.get("split") or {},
        "coverage": coverage,
        "neural": payload.get("neural"),
        "sigreg": payload.get("sigreg") or payload.get("reg_value"),
    }


def _load_metrics(metrics_path: Optional[Path]) -> dict[str, Any]:
    if metrics_path is None:
        return {}
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    return _adapt_metrics(payload)


# --------------------------------------------------------------------------- #
# Report writing
# --------------------------------------------------------------------------- #

def _render_md(report: dict[str, Any], reproduction: str) -> str:
    lines: list[str] = [
        "## P8 真实向量评测门禁报告", "",
        f"- Overall status: **{report['overall_status']}**",
        f"- Exit code: `{report['exit_code']}`",
        f"- Data source: {report['meta'].get('data_source', 'unknown')}",
        f"- Synthetic: {report['meta'].get('synthetic')}",
        "",
        f"> {report['threshold_note']}", "",
        "### 检查明细", "",
        "| ID | 名称 | 状态 | 级别 | 实测 | 阈值 | 证据 |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for c in report["checks"]:
        measured = json.dumps(c["measured"], ensure_ascii=False) if c["measured"] is not None else "—"
        threshold = json.dumps(c["threshold"], ensure_ascii=False) if c["threshold"] is not None else "—"
        evidence = str(c["evidence"]).replace("|", "/")
        lines.append(f"| {c['id']} | {c['name']} | {c['status']} | {c['severity']} | "
                     f"{measured} | {threshold} | {evidence} |")

    methods = (report.get("metrics") or {}).get("methods") or {}
    if methods:
        lines += ["", "### 基线对比（cosine / MSE / hit@5）", "",
                  "| 方法 | cosine | MSE | hit@5 |", "|---|---:|---:|---:|"]
        for name, block in methods.items():
            cos = gate._scalar_metric(block, "cosine")
            mse = gate._scalar_metric(block, "mse")
            hit = gate._scalar_metric(block, "hit_at_5")
            lines.append(f"| {name} | {reporting.fmt(cos)} | {reporting.fmt(mse)} | "
                         f"{reporting.fmt(hit)} |")

    boot = (report.get("metrics") or {}).get("bootstrap_trajectory")
    if boot:
        lines += ["", "### 轨迹级 paired bootstrap（action_ridge − state_only_ridge）",
                  f"- unit: {boot.get('unit')}；diff={reporting.fmt(boot.get('diff'))}；"
                  f"95% CI=[{reporting.fmt(boot.get('ci95_low'))}, "
                  f"{reporting.fmt(boot.get('ci95_high'))}]"]

    lines += ["", "### 复现命令", "", "```bash", reproduction, "```", ""]
    return "\n".join(lines)


def write_gate(out_dir: Path, tag: str, report: dict[str, Any],
               reproduction: str, config_source: Optional[str]) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = reporting.timestamp_now()
    base = f"p8_gate_{tag}_{ts}"
    json_path = out_dir / f"{base}.json"
    md_path = out_dir / f"{base}.md"

    report["meta"]["timestamp"] = ts
    report["meta"]["config_source"] = config_source or "default_thresholds"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_body = _render_md(report, reproduction)
    md_path.write_text(md_body, encoding="utf-8")
    return {"json": json_path, "md": md_path}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P8 real vector evaluation gate")
    parser.add_argument("--data", type=Path, help="P7 JSONL or NPZ trajectory data")
    parser.add_argument("--metrics", type=Path, help="P7 / P5 / P6 metrics JSON")
    parser.add_argument("--config", type=Path, help="gate threshold config JSON")
    parser.add_argument("--fixture", action="store_true", help="built-in synthetic fixture")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--tag", default=None)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    user_config: Optional[dict[str, Any]] = None
    config_source: Optional[str] = None
    if args.config is not None:
        user_config = json.loads(args.config.read_text(encoding="utf-8"))
        config_source = str(args.config)

    if args.fixture:
        dataset = build_fixture_dataset()
        tag = args.tag or "fixture"
    else:
        if args.data is None:
            raise SystemExit("either --data or --fixture must be supplied")
        records, dropped = _load_records(args.data)
        metrics = _load_metrics(args.metrics)
        dataset = {
            "records": records,
            "metrics": metrics,
            "meta": {"data_source": "user_provided_file", "synthetic": False,
                     "experiment_kind": "real_vector_gate",
                     "dropped_rows": dropped},
        }
        tag = args.tag or "input"

    report = gate.evaluate_gate(dataset, user_config)
    report["metrics"] = dataset["metrics"]

    reproduction = (f"python3 -m atb.p8_real_vector_gate "
                    f"{'--fixture' if args.fixture else f'--data {args.data}'} "
                    f"{'--metrics ' + str(args.metrics) if args.metrics else ''} "
                    f"{'--config ' + str(args.config) if args.config else ''} "
                    f"--out-dir {args.out_dir}")
    paths = write_gate(args.out_dir, tag, report, reproduction, config_source)

    print(json.dumps({
        "json": str(paths["json"]), "md": str(paths["md"]),
        "overall_status": report["overall_status"],
        "exit_code": report["exit_code"],
        "n_checks": len(report["checks"]),
    }, ensure_ascii=False, indent=2))
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
