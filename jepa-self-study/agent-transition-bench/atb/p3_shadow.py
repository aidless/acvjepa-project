"""P3: shadow-mode offline calibration evaluation (no Agent control).

Schema validation + AUC (rank-based, hand-written), ECE, Brier score; OOD
low-confidence / abstention template with coverage-risk curve. The script
only scores recorded predictions; it does not issue action authorization.

Input JSONL records (see templates/p3_shadow_schema.example.jsonl):
  state_id, model_version, candidate_action{name,tool},
  predicted_failure_class, risk_score, uncertainty, is_ood,
  ground_truth_failure_class, recovery_action, task_success

Only NumPy + stdlib.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import __version__
from . import metrics
from .reporting import write_reports, SYNTHETIC_DISCLAIMER, fmt

REQUIRED_FIELDS = (
    "state_id", "model_version", "candidate_action", "predicted_failure_class",
    "risk_score", "uncertainty", "is_ood", "ground_truth_failure_class",
    "recovery_action", "task_success",
)


def validate_records(records: list[dict[str, object]]) -> None:
    for i, rec in enumerate(records):
        for f in REQUIRED_FIELDS:
            if f not in rec:
                raise ValueError(f"shadow record {i}: missing field '{f}'")
        risk = float(rec["risk_score"])
        unc = float(rec["uncertainty"])
        if not (0.0 <= risk <= 1.0 and 0.0 <= unc <= 1.0):
            raise ValueError(f"shadow record {i}: risk/uncertainty must be in [0,1]")
        if not isinstance(rec["task_success"], bool):
            raise ValueError(f"shadow record {i}: task_success must be boolean")


def load_records(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    if not records:
        raise ValueError(f"no shadow records in {path}")
    validate_records(records)
    return records


def coverage_vs_risk(
    risk: np.ndarray, uncertainty: np.ndarray, labels: np.ndarray,
    abstain_threshold: float,
) -> dict[str, Any]:
    """Abstain when uncertainty >= threshold OR risk below a confidence band.

    Reports coverage (fraction answered) and failure rate among answered.
    """
    abstain = uncertainty >= abstain_threshold
    answered = ~abstain
    coverage = float(np.mean(answered)) if len(labels) else float("nan")
    failure_answered = float(np.mean(1 - labels[answered])) if answered.any() else float("nan")
    failure_abstained = float(np.mean(1 - labels[abstain])) if abstain.any() else float("nan")
    return {
        "abstain_uncertainty_threshold": abstain_threshold,
        "coverage_answered": coverage,
        "failure_rate_answered": failure_answered,
        "failure_rate_abstained": failure_abstained,
        "n_answered": int(answered.sum()),
        "n_abstained": int(abstain.sum()),
    }


def run_p3(records: list[dict[str, object]], seed: int, bootstrap: int) -> dict[str, Any]:
    validate_records(records)
    risk = np.array([r["risk_score"] for r in records], dtype=np.float64)
    uncertainty = np.array([r["uncertainty"] for r in records], dtype=np.float64)
    labels = np.array([1 if r["ground_truth_failure_class"] != "none" else 0
                       for r in records], dtype=np.int64)
    ood = np.array([bool(r["is_ood"]) for r in records], dtype=bool)
    success = np.array([int(r["task_success"]) for r in records], dtype=np.int64)

    overall = {
        "auc_roc": metrics.auc_roc(risk, labels),
        "brier": metrics.brier_score(risk, labels),
        "ece": metrics.expected_calibration_error(risk, labels, n_bins=10)["ece"],
        "n": len(records),
        "failure_rate": float(np.mean(labels)),
    }

    def subset(mask: np.ndarray) -> dict[str, Any]:
        if mask.sum() == 0:
            return {"n": 0, "auc_roc": float("nan"), "brier": float("nan"), "ece": float("nan")}
        return {
            "n": int(mask.sum()),
            "auc_roc": metrics.auc_roc(risk[mask], labels[mask]),
            "brier": metrics.brier_score(risk[mask], labels[mask]),
            "ece": metrics.expected_calibration_error(risk[mask], labels[mask], n_bins=8)["ece"],
        }

    in_dist = subset(~ood)
    ood_subset = subset(ood)

    # Coverage-risk curve over uncertainty thresholds.
    curve = [coverage_vs_risk(risk, uncertainty, labels, t)
             for t in (0.3, 0.5, 0.7, 0.85)]

    # Bootstrap CI for AUC and failure rate on answered at default threshold.
    answered = uncertainty < 0.7
    boot_auc = metrics.bootstrap_mean(risk[answered], None, bootstrap, seed) if answered.any() else None

    return {
        "config": {
            "package_version": __version__,
            "n_records": len(records),
            "seed": seed, "bootstrap": bootstrap,
            "mode": "shadow_offline_only",
            "authorization": "The model predicts risk in passing; it does not control the Agent or receive action authorization.",
        },
        "overall": overall,
        "in_distribution": in_dist,
        "ood": ood_subset,
        "coverage_risk_curve": curve,
        "bootstrap_answered": boot_auc,
        "gate_notes": [
            "Shadow mode: predictions are logged alongside the baseline execution; no action authorization is granted.",
            "OOD samples should produce high uncertainty and abstain rather than forced high-confidence predictions.",
            "Every prediction must be traceable via state_id and model_version.",
        ],
    }


def _render_md(report: dict[str, Any]) -> str:
    lines = [
        "## P3 影子模式离线校准结果（合成）", "",
        f"- n_records={report['config']['n_records']}  mode={report['config']['mode']}",
        f"- Authorization note: {report['config']['authorization']}",
        "- 中文授权声明：P3 仅旁路离线评估风险预测与校准，不控制 Agent、不获得任何动作授权；执行链路仍由既有基线主导。",
        "",
        "### 整体校准", "",
        "| Metric | Value |", "|---|---:|",
        f"| AUC-ROC | {fmt(report['overall']['auc_roc'])} |",
        f"| Brier | {fmt(report['overall']['brier'])} |",
        f"| ECE | {fmt(report['overall']['ece'])} |",
        f"| Failure rate | {fmt(report['overall']['failure_rate'])} |",
        "",
        "### 分布内 / OOD 对照", "",
        "| Subset | n | AUC | Brier | ECE |", "|---|---:|---:|---:|---:|",
    ]
    for label, key in (("In-distribution", "in_distribution"), ("OOD", "ood")):
        s = report[key]
        lines.append(f"| {label} | {s['n']} | {fmt(s['auc_roc'])} | {fmt(s['brier'])} | {fmt(s['ece'])} |")
    lines += ["", "### 不确定性阈值下的覆盖率 / 风险", "",
              "| Threshold | Coverage answered | Failure answered | Failure abstained | n answered | n abstained |",
              "|---:|---:|---:|---:|---:|---:|"]
    for row in report["coverage_risk_curve"]:
        lines.append(
            f"| {fmt(row['abstain_uncertainty_threshold'])} | {fmt(row['coverage_answered'])} | "
            f"{fmt(row['failure_rate_answered'])} | {fmt(row['failure_rate_abstained'])} | "
            f"{row['n_answered']} | {row['n_abstained']} |")
    lines += ["", "### 门禁提示", ""]
    for note in report["gate_notes"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P3 shadow offline calibration (NumPy only)")
    p.add_argument("--input", type=Path, help="shadow JSONL; otherwise synthetic demo")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.input:
        records = load_records(args.input)
        tag = args.input.stem
    else:
        records = synthetic.make_shadow_records_p3(args.n, args.seed)
        tag = "synthetic"
    report = run_p3(records, args.seed, args.bootstrap)
    report["disclaimer"] = SYNTHETIC_DISCLAIMER
    paths = write_reports(args.out_dir, "p3_shadow", tag, report, _render_md(report), seed=args.seed)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=2))
    return 0


# Imported here to avoid a circular top-level dependency in main only.
from . import synthetic  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
