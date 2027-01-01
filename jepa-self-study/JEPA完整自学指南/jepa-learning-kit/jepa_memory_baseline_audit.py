#!/usr/bin/env python3
"""Offline baseline audit for JEPA-style memory transition predictors.

This script does not train a JEPA model. It verifies whether a frozen embedding
transition task has signal beyond simple baselines before spending compute on a
predictor, EMA target encoder, SIGReg, or action-conditioned world model.

Only NumPy is required.

Examples:
    python jepa_memory_baseline_audit.py --demo --n 1006 --dim 1024 \
        --bootstrap 5000 --output jepa_memory_audit_demo.json

    python jepa_memory_baseline_audit.py --pairs memory_pairs.npz \
        --group-split --knn-k 10 --output memory_audit.json

NPZ format:
    X      float array [N, D] : state_before embeddings
    Y      float array [N, D] : state_after embeddings
    groups optional array [N] : user/session/node/task ids
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return l2_normalize(a) @ l2_normalize(b).T


def pair_cosine(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.sum(l2_normalize(pred) * l2_normalize(target), axis=1)


def cosine_hit_rate(pred: np.ndarray, target: np.ndarray, threshold: float = 0.8) -> float:
    return float(np.mean(pair_cosine(pred, target) > threshold))


def variance_ratio(pred: np.ndarray, target: np.ndarray) -> float:
    denom = float(np.var(target))
    if denom <= 1e-12:
        return float("nan")
    return float(np.var(pred) / denom)


def hit_at_k(
    queries: np.ndarray,
    candidate_bank: np.ndarray,
    true_index: np.ndarray,
    k: int = 5,
) -> float:
    """Fraction of queries whose true target is in top-k cosine candidates."""
    if len(queries) == 0:
        return float("nan")
    k = min(k, candidate_bank.shape[0])
    sims = cosine_matrix(queries, candidate_bank)
    top_idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    matches = np.any(top_idx == true_index[:, None], axis=1)
    return float(np.mean(matches))


def bootstrap_mean_diff(
    a: np.ndarray,
    b: np.ndarray,
    groups: np.ndarray | None,
    n_resamples: int,
    seed: int,
) -> dict[str, float]:
    """Paired bootstrap for mean(a)-mean(b).

    If groups are supplied, resample unique groups and gather all rows in each
    selected group. Otherwise resample individual pairs.
    """
    rng = np.random.default_rng(seed)
    n = len(a)

    if groups is not None:
        unique_groups = np.unique(groups)
        group_to_rows = {g: np.where(groups == g)[0] for g in unique_groups}
        draws = rng.integers(0, len(unique_groups), size=(n_resamples, len(unique_groups)))
        means = np.empty(n_resamples)
        for i, chosen in enumerate(draws):
            rows = np.concatenate([group_to_rows[unique_groups[j]] for j in chosen])
            means[i] = np.mean(a[rows] - b[rows])
    else:
        idx = rng.integers(0, n, size=(n_resamples, n))
        means = np.mean(a[idx] - b[idx], axis=1)

    return {
        "diff": float(np.mean(a - b)),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "resamples": int(n_resamples),
        "unit": "group" if groups is not None else "pair",
    }


def ridge_fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Closed-form multi-output ridge regression."""
    d = x_train.shape[1]
    gram = x_train.T @ x_train + alpha * np.eye(d)
    rhs = x_train.T @ y_train
    coef = np.linalg.solve(gram, rhs)
    return x_test @ coef


def knn_conditional_mean(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """Mean target of the k nearest training sources by cosine similarity."""
    k = min(k, len(x_train))
    sims = cosine_matrix(x_test, x_train)
    nearest = np.argsort(-sims, axis=1)[:, :k]
    return np.mean(y_train[nearest], axis=1)


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    return mean, np.maximum(std, 1e-8)


def apply_standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def random_split(n: int, test_ratio: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(round(n * test_ratio))
    test_mask = np.zeros(n, dtype=bool)
    test_mask[perm[:n_test]] = True
    return test_mask


def group_split(groups: np.ndarray, test_ratio: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    rng.shuffle(unique_groups)
    n_test_groups = int(round(len(unique_groups) * test_ratio))
    test_groups = set(unique_groups[:n_test_groups].tolist())
    return np.isin(groups, list(test_groups))


def make_demo_data(n: int, dim: int, seed: int) -> tuple[np.ndarray, np.ndarray, None]:
    """Create anisotropic data with a strong mean direction but no source transition.

    The shared mean direction makes identity/global-mean baselines strong. The
    independent source and target noise intentionally contains no learnable
    conditional transition signal; this is a smoke-test dataset, not a claim about
    real memory data.
    """
    rng = np.random.default_rng(seed)
    mean_dir = rng.normal(size=dim)
    mean_dir /= np.linalg.norm(mean_dir)

    # The low per-coordinate noise keeps the shared mean direction dominant;
    # with dim=1024, 0.35 noise per coordinate would otherwise have norm ~11.
    x = 0.03 * rng.normal(size=(n, dim)) + 1.4 * mean_dir
    y = 0.03 * rng.normal(size=(n, dim)) + 1.4 * mean_dir
    return x.astype(np.float64), y.astype(np.float64), None


def evaluate_methods(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    test_groups: np.ndarray | None,
    knn_k: int,
    ridge_alpha: float,
    bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    methods: dict[str, np.ndarray] = {
        "identity": x_test,
        "global_mean": np.repeat(np.mean(y_train, axis=0, keepdims=True), len(x_test), axis=0),
        "source_knn_mean": knn_conditional_mean(x_train, y_train, x_test, knn_k),
        "ridge": ridge_fit_predict(x_train, y_train, x_test, ridge_alpha),
    }

    global_cos = pair_cosine(methods["global_mean"], y_test)
    results: dict[str, Any] = {}

    for name, pred in methods.items():
        cos = pair_cosine(pred, y_test)
        results[name] = {
            "cos_mean": float(np.mean(cos)),
            "cos_std": float(np.std(cos)),
            "variance_ratio": variance_ratio(pred, y_test),
            "hit_rate_cos_gt_0_8": cosine_hit_rate(pred, y_test),
            "hit_at_5": hit_at_k(pred, y_test, np.arange(len(y_test)), k=5),
            "bootstrap_minus_global_mean": bootstrap_mean_diff(
                cos,
                global_cos,
                test_groups,
                bootstrap,
                seed + 1,
            ),
        }

    return results


def run_audit(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    group_split_flag: bool,
    test_ratio: float,
    seed: int,
    knn_k: int,
    ridge_alpha: float,
    bootstrap: int,
) -> dict[str, Any]:
    if len(x) != len(y):
        raise ValueError("X and Y must have the same number of rows")
    if groups is not None and len(groups) != len(x):
        raise ValueError("groups must have the same number of rows as X/Y")

    if group_split_flag:
        if groups is None:
            raise ValueError("--group-split requires a groups array in the NPZ file")
        test_mask = group_split(groups, test_ratio, seed)
    else:
        test_mask = random_split(len(x), test_ratio, seed)

    x_train, y_train = x[~test_mask], y[~test_mask]
    x_test, y_test = x[test_mask], y[test_mask]
    test_groups = groups[test_mask] if groups is not None else None

    raw = evaluate_methods(
        x_train,
        y_train,
        x_test,
        y_test,
        test_groups,
        knn_k,
        ridge_alpha,
        bootstrap,
        seed,
    )

    x_mean, x_std = standardize_fit(x_train)
    y_mean, y_std = standardize_fit(y_train)
    x_train_s = apply_standardize(x_train, x_mean, x_std)
    y_train_s = apply_standardize(y_train, y_mean, y_std)
    x_test_s = apply_standardize(x_test, x_mean, x_std)
    y_test_s = apply_standardize(y_test, y_mean, y_std)

    standardized = evaluate_methods(
        x_train_s,
        y_train_s,
        x_test_s,
        y_test_s,
        test_groups,
        knn_k,
        ridge_alpha,
        bootstrap,
        seed + 100,
    )

    return {
        "n_total": int(len(x)),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "dim": int(x.shape[1]),
        "split": "group" if group_split_flag else "random_pair",
        "test_ratio": test_ratio,
        "seed": seed,
        "knn_k": knn_k,
        "ridge_alpha": ridge_alpha,
        "raw_space": raw,
        "standardized_space": standardized,
        "notes": [
            "Cosine and variance ratios are process metrics; downstream hit@k/task success are primary.",
            "Pair bootstrap assumes independent rows; use group bootstrap for user/session/node clusters.",
            "A predictor below global/source-conditional mean should not be shipped as a retrieval signal.",
            "This script does not implement JEPA training, EMA target encoders, SIGReg, or action conditioning.",
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="generate a synthetic anisotropic dataset")
    parser.add_argument("--pairs", type=Path, help="NPZ file with X, Y, and optional groups")
    parser.add_argument("--output", type=Path, default=Path("jepa_memory_audit.json"))
    parser.add_argument("--n", type=int, default=1006, help="demo sample count")
    parser.add_argument("--dim", type=int, default=1024, help="demo embedding dimension")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--group-split", action="store_true", help="split by groups instead of random rows")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.demo:
        x, y, groups = make_demo_data(args.n, args.dim, args.seed)
    else:
        if args.pairs is None:
            raise SystemExit("Either --demo or --pairs PATH is required")
        with np.load(args.pairs, allow_pickle=False) as data:
            x = data["X"].astype(np.float64)
            y = data["Y"].astype(np.float64)
            groups = data["groups"] if "groups" in data else None

    report = run_audit(
        x=x,
        y=y,
        groups=groups,
        group_split_flag=args.group_split,
        test_ratio=args.test_ratio,
        seed=args.seed,
        knn_k=args.knn_k,
        ridge_alpha=args.ridge_alpha,
        bootstrap=args.bootstrap,
    )

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
