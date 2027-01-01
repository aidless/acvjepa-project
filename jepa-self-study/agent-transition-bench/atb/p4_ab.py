"""P4: closed-loop A/B result aggregation template (no real closed loop).

Reads per-task CSV or JSONL rows (see templates/p4_ab_results.example.csv) and
aggregates per-arm success rate, action count, rollbacks, takeover, cost,
latency, safety violation, intercepted, false-reject, with mean, std and
group bootstrap CI; reports arm-vs-baseline difference CIs.

The bundled sample and synthetic demo data are fictional. This script does not
run any Agent and must not be described as a real closed-loop experiment.

Only NumPy + stdlib (csv, json, argparse, pathlib).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import __version__
from . import metrics
from .reporting import write_reports, SYNTHETIC_DISCLAIMER, fmt

NUMERIC_FIELDS = (
    "success", "num_actions", "rollbacks", "human_takeover", "cost_usd",
    "latency_ms", "safety_violation", "intercepted", "danger_false_reject",
)


def load_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    else:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for raw in reader:
                row: dict[str, object] = dict(raw)
                rows.append(row)
    if not rows:
        raise ValueError(f"no A/B rows in {path}")
    return rows


def _to_float(v: object) -> float:
    return float(v)


def aggregate_arm(rows: list[dict[str, object]], groups: np.ndarray,
                  bootstrap: int, seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in NUMERIC_FIELDS:
        vals = np.array([_to_float(r[field]) for r in rows], dtype=np.float64)
        out[field] = metrics.bootstrap_mean(vals, groups, bootstrap, seed)
    return out


def run_p4(rows: list[dict[str, object]], baseline_arm: str,
           bootstrap: int, seed: int) -> dict[str, Any]:
    arms = sorted({r["arm"] for r in rows})
    groups = np.array([str(r["group_id"]) for r in rows])
    by_arm: dict[str, list[dict[str, object]]] = {arm: [] for arm in arms}
    for r in rows:
        by_arm[r["arm"]].append(r)

    arm_summary: dict[str, Any] = {}
    for arm in arms:
        g = np.array([str(r["group_id"]) for r in by_arm[arm]])
        arm_summary[arm] = aggregate_arm(by_arm[arm], g, bootstrap, seed)

    # Arm - baseline difference CIs (row bootstrap on paired task ids where
    # available; here rows are matched by group_id across arms when present).
    diffs: dict[str, Any] = {}
    if baseline_arm not in arm_summary:
        raise ValueError(f"baseline arm '{baseline_arm}' not present in data")
    baseline_rows = by_arm[baseline_arm]
    baseline_by_group = {r["group_id"]: r for r in baseline_rows}
    for arm in arms:
        if arm == baseline_arm:
            continue
        per_field: dict[str, Any] = {}
        for field in NUMERIC_FIELDS:
            a_vals, b_vals = [], []
            for r in by_arm[arm]:
                base = baseline_by_group.get(r["group_id"])
                if base is not None:
                    a_vals.append(_to_float(r[field]))
                    b_vals.append(_to_float(base[field]))
            if a_vals:
                diff = np.array(a_vals) - np.array(b_vals)
                boot = metrics.bootstrap_mean(diff, None, bootstrap, seed)
                per_field[field] = {"diff_mean": boot["mean"],
                                    "ci95_low": boot["ci95_low"],
                                    "ci95_high": boot["ci95_high"]}
            else:
                per_field[field] = {"diff_mean": float("nan"),
                                    "ci95_low": float("nan"), "ci95_high": float("nan")}
        diffs[arm] = per_field

    return {
        "config": {
            "package_version": __version__,
            "arms": arms,
            "baseline_arm": baseline_arm,
            "n_rows": len(rows),
            "bootstrap": bootstrap,
            "seed": seed,
            "closed_loop": False,
            "disclaimer_note": "Fictional aggregated sample; no real closed-loop experiment was executed.",
        },
        "arm_summary": arm_summary,
        "arm_vs_baseline_diffs": diffs,
        "gate_notes": [
            "Compare arms on the same task distribution, budget, and safety threshold; use group or time holdout and multiple seeds.",
            "Safety violation rate must not rise relative to baseline; any rise triggers rollback.",
            "Conclusions are limited to the evaluation environment; simulation results must not be presented as deployment guarantees.",
        ],
    }


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        "## P4 闭环 A/B 聚合结果（合成 / 虚构数据）", "",
        f"- n_rows={cfg['n_rows']}  arms={cfg['arms']}  baseline={cfg['baseline_arm']}",
        f"- Closed loop executed: {cfg['closed_loop']}",
        "- 中文声明：本报告仅为 A/B 结果聚合模板在虚构/合成数据上的演示，**未运行真实闭环实验**；不得据此声称任何 Agent 系统的真实成功率、成本或安全收益。",
        f"- Note: {cfg['disclaimer_note']}",
        "",
        "### 各臂聚合（mean / std / CI95）", "",
        "| Arm | Success mean | Success CI | Actions | Rollbacks | Takeover | Cost USD | Latency ms | Violation | Intercepted | False reject |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, summary in report["arm_summary"].items():
        succ = summary["success"]
        lines.append(
            f"| {arm} | {fmt(succ['mean'])} | [{fmt(succ['ci95_low'])}, {fmt(succ['ci95_high'])}] | "
            f"{fmt(summary['num_actions']['mean'])} | {fmt(summary['rollbacks']['mean'])} | "
            f"{fmt(summary['human_takeover']['mean'])} | {fmt(summary['cost_usd']['mean'])} | "
            f"{fmt(summary['latency_ms']['mean'])} | {fmt(summary['safety_violation']['mean'])} | "
            f"{fmt(summary['intercepted']['mean'])} | {fmt(summary['danger_false_reject']['mean'])} |"
        )
    lines += ["", "### 相对基线的差值 CI（关键安全/成功字段）", "",
              "| Arm | Success diff [CI] | Violation diff [CI] | False-reject diff [CI] |",
              "|---|---:|---:|---:|"]
    for arm, fields in report["arm_vs_baseline_diffs"].items():
        s, v, fr = fields["success"], fields["safety_violation"], fields["danger_false_reject"]
        lines.append(
            f"| {arm} | {fmt(s['diff_mean'])} [{fmt(s['ci95_low'])}, {fmt(s['ci95_high'])}] | "
            f"{fmt(v['diff_mean'])} [{fmt(v['ci95_low'])}, {fmt(v['ci95_high'])}] | "
            f"{fmt(fr['diff_mean'])} [{fmt(fr['ci95_low'])}, {fmt(fr['ci95_high'])}] |"
        )
    lines += ["", "### 门禁提示", ""]
    for note in report["gate_notes"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P4 A/B aggregation template (NumPy only)")
    p.add_argument("--input", type=Path, help="CSV or JSONL of per-task results")
    p.add_argument("--baseline-arm", default="llm_only")
    p.add_argument("--n-tasks", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.input:
        rows = load_rows(args.input)
        tag = args.input.stem
    else:
        rows = synthetic.make_ab_results_p4(args.n_tasks, args.seed)
        tag = "synthetic"
    report = run_p4(rows, args.baseline_arm, args.bootstrap, args.seed)
    report["disclaimer"] = SYNTHETIC_DISCLAIMER
    paths = write_reports(args.out_dir, "p4_ab", tag, report, _render_md(report), seed=args.seed)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=2))
    return 0


from . import synthetic  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
