"""P1: action-conditioned vs state-only predictor comparison.

Adapted from jepa_action_conditioning_experiment.py (one-hot action conditioning,
random split + held-out action split, MSE / cosine / hit@5, paired CI).
Rewritten for atb; adds tool and relation-type one-hot blocks and held-out
tool split. The held-out splits honestly report degradation of the one-hot
action model on unseen categories.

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
from . import baselines
from . import synthetic
from .reporting import write_reports, SYNTHETIC_DISCLAIMER, fmt


def _predictors(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray,
    feat_train: Optional[np.ndarray], feat_test: Optional[np.ndarray],
    ridge_alpha: float, knn_k: int,
) -> dict[str, np.ndarray]:
    preds: dict[str, np.ndarray] = {
        "global_mean": baselines.global_mean_predict(y_train, len(x_test)),
        "identity": x_test,
    }
    preds["source_only_ridge"] = baselines.ridge_fit_predict(x_train, y_train, x_test, ridge_alpha)
    preds["source_only_knn"] = baselines.knn_conditional_mean(x_train, y_train, x_test, knn_k)
    if feat_train is not None and feat_test is not None:
        xc_train = np.concatenate([x_train, feat_train], axis=1)
        xc_test = np.concatenate([x_test, feat_test], axis=1)
        preds["action_conditioned_ridge"] = baselines.ridge_fit_predict(
            xc_train, y_train, xc_test, ridge_alpha)
        preds["action_conditioned_knn"] = baselines.knn_conditional_mean(
            xc_train, y_train, xc_test, knn_k)
    return preds


def _metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "mse": metrics.mse(pred, y),
        "cosine": metrics.cosine_mean(pred, y),
        "hit_at_5": metrics.hit_at_k(pred, y, np.arange(len(y)), k=5),
    }


def _evaluate_split(
    x: np.ndarray, y: np.ndarray, feat: Optional[np.ndarray],
    train_mask: np.ndarray, test_mask: np.ndarray,
    ridge_alpha: float, knn_k: int, bootstrap: int, seed: int,
) -> dict[str, Any]:
    xtr, ytr = x[train_mask], y[train_mask]
    xte, yte = x[test_mask], y[test_mask]
    ftr = feat[train_mask] if feat is not None else None
    fte = feat[test_mask] if feat is not None else None
    preds = _predictors(xtr, ytr, xte, ftr, fte, ridge_alpha, knn_k)

    out: dict[str, Any] = {}
    base_cos = metrics.pair_cosine(preds["global_mean"], yte)
    for name, pred in preds.items():
        m = _metrics(pred, yte)
        cos = metrics.pair_cosine(pred, yte)
        m["bootstrap_minus_global_mean"] = metrics.bootstrap_mean_diff(
            cos, base_cos, None, bootstrap, seed)
        out[name] = m
    return out


def run_p1(
    n: int, dim: int, n_actions: int, seeds: int,
    ridge_alpha: float, knn_k: int, bootstrap: int, seed_base: int,
) -> dict[str, Any]:
    per_seed: list[dict[str, Any]] = []
    for s in range(seeds):
        seed = seed_base + s
        data = synthetic.make_pairs_p1(n, dim, n_actions, seed)
        X, Y = data["X"], data["Y"]
        action_dicts = data["actions"]
        feat = baselines.encode_action_feature(action_dicts)
        action_idx = data["action_idx"]

        # Random row split: every action appears on both sides.
        rng = np.random.default_rng(seed + 1000)
        perm = rng.permutation(n)
        n_test = int(round(0.2 * n))
        random_test = np.zeros(n, dtype=bool)
        random_test[perm[:n_test]] = True

        random_metrics = _evaluate_split(X, Y, feat, ~random_test, random_test,
                                        ridge_alpha, knn_k, bootstrap, seed)

        # Held-out action: last action absent from training.
        held_action = n_actions - 1
        train_mask = action_idx != held_action
        test_mask = action_idx == held_action
        held_action_metrics = _evaluate_split(X, Y, feat, train_mask, test_mask,
                                              ridge_alpha, knn_k, bootstrap, seed + 1)

        # Held-out tool: hold out the last tool category index.
        held_tool_id = int(data["tool_idx"].max())
        train_mask_t = data["tool_idx"] != held_tool_id
        test_mask_t = ~train_mask_t
        held_tool_metrics = _evaluate_split(X, Y, feat, train_mask_t, test_mask_t,
                                            ridge_alpha, knn_k, bootstrap, seed + 2)

        per_seed.append({
            "seed": seed,
            "random_split": random_metrics,
            "held_out_action_split": held_action_metrics,
            "held_out_tool_split": held_tool_metrics,
        })

    # Aggregate mean/std across seeds per split/method/metric.
    def aggregate(split_name: str) -> dict[str, dict[str, dict[str, float]]]:
        methods = list(per_seed[0][split_name].keys())
        out: dict[str, dict[str, dict[str, float]]] = {}
        for method in methods:
            metric_names = list(per_seed[0][split_name][method].keys())
            out[method] = {}
            for metric in metric_names:
                vals = [r[split_name][method][metric] for r in per_seed]
                vals_arr = np.array([v for v in vals if isinstance(v, (int, float)) and v == v])
                if len(vals_arr) == 0:
                    out[method][metric] = {"mean": float("nan"), "std": float("nan")}
                else:
                    out[method][metric] = {
                        "mean": float(np.mean(vals_arr)),
                        "std": float(np.std(vals_arr)),
                    }
        return out

    return {
        "config": {
            "package_version": __version__,
            "n_per_seed": n, "dim": dim, "n_actions": n_actions,
            "seeds": list(range(seed_base, seed_base + seeds)),
            "ridge_alpha": ridge_alpha, "knn_k": knn_k, "bootstrap": bootstrap,
            "test_ratio": 0.2,
        },
        "random_split_aggregate": aggregate("random_split"),
        "held_out_action_aggregate": aggregate("held_out_action_split"),
        "held_out_tool_aggregate": aggregate("held_out_tool_split"),
        "per_seed": per_seed,
        "interpretation": [
            "Synthetic data contain a persistent state component and an action-specific transition component.",
            "State-only predictors recover the persistent component but average over action branches.",
            "Action conditioning helps on in-distribution splits; one-hot encoding cannot invent unseen action/tool effects, so held-out splits show expected degradation.",
            "This controlled identifiability smoke test does not evidence generalization of a large JEPA model.",
        ],
    }


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        "## P1 动作条件对照结果（合成）", "",
        f"- n_per_seed={cfg['n_per_seed']}  dim={cfg['dim']}  n_actions={cfg['n_actions']}  seeds={cfg['seeds']}",
        f"- ridge_alpha={cfg['ridge_alpha']}  knn_k={cfg['knn_k']}  bootstrap={cfg['bootstrap']}",
        "",
    ]
    for split_key, title in (
        ("random_split_aggregate", "同分布随机划分"),
        ("held_out_action_aggregate", "动作留出划分"),
        ("held_out_tool_aggregate", "工具留出划分"),
    ):
        lines += [f"### {title}", "",
                  "| Method | MSE mean | MSE std | cosine mean | cosine std | hit@5 mean | hit@5 std |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for method, metrics_dict in report[split_key].items():
            row = [method]
            for metric in ("mse", "cosine", "hit_at_5"):
                row.append(fmt(metrics_dict[metric]["mean"]))
                row.append(fmt(metrics_dict[metric]["std"]))
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines += ["### 解读", ""]
    for note in report["interpretation"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P1 action conditioning comparison (NumPy only)")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--dim", type=int, default=24)
    p.add_argument("--actions", type=int, default=4)
    p.add_argument("--seed-base", type=int, default=42)
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    p.add_argument("--knn-k", type=int, default=10)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_p1(args.n, args.dim, args.actions, args.seeds,
                    args.ridge_alpha, args.knn_k, args.bootstrap, args.seed_base)
    report["disclaimer"] = SYNTHETIC_DISCLAIMER
    paths = write_reports(args.out_dir, "p1_action", f"a{args.actions}", report,
                          _render_md(report), seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
