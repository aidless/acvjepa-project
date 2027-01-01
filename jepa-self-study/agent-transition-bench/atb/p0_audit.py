"""P0: zero-information baseline audit CLI.

Adapted from jepa_memory_baseline_audit.py (identity / global_mean / source-kNN /
closed-form Ridge, cosine, variance_ratio, hit@k, row + group bootstrap,
random/group/time splits, standardize). Rewritten for atb; no parent imports.

Input:
  --demo                       generate synthetic pairs
  --input PATH                 JSONL or NPZ
  --split random|group|time
Outputs JSON + Markdown under outputs/.

Only NumPy + stdlib.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import __version__
from . import data as data_mod
from . import metrics
from . import baselines
from . import synthetic
from .reporting import write_reports, SYNTHETIC_DISCLAIMER, fmt


def _evaluate(
    x_train: np.ndarray, y_train: np.ndarray,
    x_test: np.ndarray, y_test: np.ndarray,
    test_groups: Optional[np.ndarray],
    knn_k: int, ridge_alpha: float, bootstrap: int, seed: int,
) -> dict[str, Any]:
    n_test = len(x_test)
    methods: dict[str, np.ndarray] = {
        "identity": x_test,
        "global_mean": baselines.global_mean_predict(y_train, n_test),
        "source_knn_mean": baselines.knn_conditional_mean(x_train, y_train, x_test, knn_k),
        "ridge": baselines.ridge_fit_predict(x_train, y_train, x_test, ridge_alpha),
    }
    global_cos = metrics.pair_cosine(methods["global_mean"], y_test)
    results: dict[str, Any] = {}
    for name, pred in methods.items():
        cos = metrics.pair_cosine(pred, y_test)
        results[name] = {
            "cos_mean": metrics.cosine_mean(pred, y_test),
            "cos_std": float(np.std(cos)) if len(cos) else float("nan"),
            "variance_ratio": metrics.variance_ratio(pred, y_test),
            "hit_at_5": metrics.hit_at_k(pred, y_test, np.arange(len(y_test)), k=5),
            "bootstrap_minus_global_mean": metrics.bootstrap_mean_diff(
                cos, global_cos, test_groups, bootstrap, seed + 1,
            ),
        }
    return results


def run_audit(
    X: np.ndarray, Y: np.ndarray, groups: Optional[np.ndarray],
    timestamps: Optional[np.ndarray], split: str, test_ratio: float, seed: int,
    knn_k: int, ridge_alpha: float, bootstrap: int,
) -> dict[str, Any]:
    if len(X) != len(Y):
        raise ValueError("X and Y must have the same number of rows")
    test_mask = data_mod.split_dataset(groups, timestamps, len(X), split, test_ratio, seed)
    train_mask = ~test_mask
    x_train, y_train = X[train_mask], Y[train_mask]
    x_test, y_test = X[test_mask], Y[test_mask]
    test_groups = groups[test_mask] if groups is not None else None

    raw = _evaluate(x_train, y_train, x_test, y_test, test_groups,
                    knn_k, ridge_alpha, bootstrap, seed)

    x_mean, x_std = baselines.standardize_fit(x_train)
    y_mean, y_std = baselines.standardize_fit(y_train)
    xs_tr = baselines.apply_standardize(x_train, x_mean, x_std)
    ys_tr = baselines.apply_standardize(y_train, y_mean, y_std)
    xs_te = baselines.apply_standardize(x_test, x_mean, x_std)
    ys_te = baselines.apply_standardize(y_test, y_mean, y_std)
    std = _evaluate(xs_tr, ys_tr, xs_te, ys_te, test_groups,
                    knn_k, ridge_alpha, bootstrap, seed + 100)

    return {
        "config": {
            "package_version": __version__,
            "n_total": int(len(X)), "n_train": int(len(x_train)), "n_test": int(len(x_test)),
            "dim": int(X.shape[1]), "split": split, "test_ratio": test_ratio,
            "seed": seed, "knn_k": knn_k, "ridge_alpha": ridge_alpha,
            "bootstrap": bootstrap,
        },
        "raw_space": raw,
        "standardized_space": std,
        "gate_notes": [
            "Increment over global_mean is supported only when the paired 95% CI does not cross 0.",
            "Random row split is a smoke test; formal generalization claims need group or time split.",
            "Cosine / variance ratio are process metrics; downstream retrieval or task success are primary.",
        ],
    }


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        "## P0 基线审计结果（合成）",
        "",
        f"- n_total={cfg['n_total']}  n_train={cfg['n_train']}  n_test={cfg['n_test']}  dim={cfg['dim']}",
        f"- split=`{cfg['split']}`  test_ratio={cfg['test_ratio']}  seed={cfg['seed']}",
        f"- knn_k={cfg['knn_k']}  ridge_alpha={cfg['ridge_alpha']}  bootstrap={cfg['bootstrap']}",
        "",
    ]
    for space, label in (("raw_space", "原始空间"), ("standardized_space", "标准化空间")):
        lines += [f"### {label}", "",
                  "| Method | cos_mean | cos_std | variance_ratio | hit@5 | diff vs global_mean | CI95 low | CI95 high | CI crosses 0 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|:--:|"]
        for method, m in report[space].items():
            boot = m["bootstrap_minus_global_mean"]
            lo, hi = boot["ci95_low"], boot["ci95_high"]
            crosses = "?"
            if lo == lo and hi == hi:
                crosses = "yes" if (lo <= 0 <= hi) else "no"
            lines.append(
                f"| {method} | {fmt(m['cos_mean'])} | {fmt(m['cos_std'])} | {fmt(m['variance_ratio'])} | "
                f"{fmt(m['hit_at_5'])} | {fmt(boot['diff'])} | {fmt(lo)} | {fmt(hi)} | {crosses} |"
            )
        lines.append("")
    lines += ["### 门禁提示", ""]
    for note in report["gate_notes"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P0 offline baseline audit (NumPy only)")
    p.add_argument("--demo", action="store_true", help="generate synthetic pairs")
    p.add_argument("--input", type=Path, help="JSONL or NPZ file")
    p.add_argument("--split", choices=["random", "group", "time"], default="random")
    p.add_argument("--test-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--knn-k", type=int, default=10)
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--strict-leak", action="store_true", default=True,
                   help="raise on leaked source-side field names")
    p.add_argument("--lenient-leak", action="store_true",
                   help="warn instead of raise on leakage")
    p.add_argument("--signal", choices=["no_transition", "weak_transition"],
                   default="no_transition")
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    strict = not args.lenient_leak

    if args.demo:
        synth = synthetic.make_pairs_p0(args.n, args.dim, args.seed, signal=args.signal)
        X, Y = synth["X"], synth["Y"]
        groups, timestamps = synth["groups"], synth["timestamps"]
        source_tag = "synthetic"
    else:
        if args.input is None:
            raise SystemExit("--demo or --input PATH is required")
        if args.input.suffix == ".npz":
            loaded = data_mod.load_npz(args.input)
        else:
            loaded = data_mod.load_jsonl(args.input, strict_leak=strict)
        X, Y = loaded["X"], loaded["Y"]
        groups, timestamps = loaded["groups"], loaded["timestamps"]
        source_tag = args.input.stem

    report = run_audit(X, Y, groups, timestamps, args.split, args.test_ratio,
                       args.seed, args.knn_k, args.ridge_alpha, args.bootstrap)
    report["data_source"] = source_tag
    report["disclaimer"] = SYNTHETIC_DISCLAIMER

    tag = f"{args.split}_{source_tag}"
    paths = write_reports(args.out_dir, "p0_audit", tag, report, _render_md(report), seed=args.seed)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
