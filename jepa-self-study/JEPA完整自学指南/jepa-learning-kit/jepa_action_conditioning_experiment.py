#!/usr/bin/env python3
"""Synthetic offline experiment: when does a JEPA-style transition predictor
need an explicit action/relation condition?

This is not a claim that a real JEPA model works. It isolates a simple
identifiability fact: if the next state depends on an unobserved action, a
state-only predictor can only learn an average over action branches.

Only NumPy is required.

Example:
    python jepa_action_conditioning_experiment.py \
        --seeds 5 --n 2048 --dim 64 --output action_conditioning_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def cosine(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.sum(l2_normalize(pred) * l2_normalize(target), axis=1)))


def mse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2))


def hit_at_k(pred: np.ndarray, bank: np.ndarray, true_idx: np.ndarray, k: int = 5) -> float:
    k = min(k, bank.shape[0])
    sims = l2_normalize(pred) @ l2_normalize(bank).T
    top = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    return float(np.mean(np.any(top == true_idx[:, None], axis=1)))


def ridge_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    x_mean = x_train.mean(axis=0)
    x_std = np.maximum(x_train.std(axis=0), 1e-8)
    y_mean = y_train.mean(axis=0)
    y_std = np.maximum(y_train.std(axis=0), 1e-8)

    xtr = (x_train - x_mean) / x_std
    ytr = (y_train - y_mean) / y_std
    xte = (x_test - x_mean) / x_std

    gram = xtr.T @ xtr + alpha * np.eye(xtr.shape[1])
    coef = np.linalg.solve(gram, xtr.T @ ytr)
    pred = xte @ coef
    return pred * y_std + y_mean


def make_data(seed: int, n: int, dim: int, n_actions: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mean_dir = rng.normal(size=dim)
    mean_dir /= np.linalg.norm(mean_dir)

    # Persistent state direction plus state-specific variation.
    state = 1.2 * mean_dir + 0.25 * rng.normal(size=(n, dim))

    # Each action has a different transition vector. The action is not derivable
    # from the current state in this synthetic setup.
    action_vectors = rng.normal(size=(n_actions, dim)) * 0.8
    actions = rng.integers(0, n_actions, size=n)
    noise = 0.12 * rng.normal(size=(n, dim))
    next_state = state + action_vectors[actions] + noise

    onehot = np.zeros((n, n_actions), dtype=np.float64)
    onehot[np.arange(n), actions] = 1.0
    return state, next_state, onehot


def evaluate_split(
    x: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    n_actions: int,
) -> dict[str, dict[str, float]]:
    xtr, ytr, atr = x[train_mask], y[train_mask], a[train_mask]
    xte, yte, ate = x[test_mask], y[test_mask], a[test_mask]

    global_mean = np.repeat(ytr.mean(axis=0, keepdims=True), len(xte), axis=0)
    identity = xte

    action_mean = np.repeat(ytr.mean(axis=0, keepdims=True), len(yte), axis=0)
    for action_id in range(n_actions):
        mask = atr[:, action_id] > 0.5
        test_mask = ate[:, action_id] > 0.5
        if mask.any() and test_mask.any():
            action_mean[test_mask] = ytr[mask].mean(axis=0)

    source_ridge = ridge_predict(xtr, ytr, xte)
    action_ridge = ridge_predict(np.concatenate([xtr, atr], axis=1), ytr,
                                 np.concatenate([xte, ate], axis=1))

    preds = {
        "global_mean": global_mean,
        "identity": identity,
        "action_mean": action_mean,
        "source_only_ridge": source_ridge,
        "action_conditioned_ridge": action_ridge,
    }

    return {
        name: {
            "mse": mse(pred, yte),
            "cosine": cosine(pred, yte),
            "hit_at_5": hit_at_k(pred, yte, np.arange(len(yte)), k=5),
        }
        for name, pred in preds.items()
    }


def bootstrap_cos_diff(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    y: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    cos_a = np.sum(l2_normalize(pred_a) * l2_normalize(y), axis=1)
    cos_b = np.sum(l2_normalize(pred_b) * l2_normalize(y), axis=1)
    diff = cos_a - cos_b
    idx = rng.integers(0, len(y), size=(n_resamples, len(y)))
    means = diff[idx].mean(axis=1)
    return {
        "cos_diff": float(diff.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
    }


def run_seed(seed: int, n: int, dim: int, n_actions: int) -> dict:
    x, y, a = make_data(seed, n, dim, n_actions)
    rng = np.random.default_rng(seed + 1000)

    # Random row split: all actions appear in train and test.
    perm = rng.permutation(n)
    n_test = int(0.2 * n)
    random_test = np.zeros(n, dtype=bool)
    random_test[perm[:n_test]] = True

    random_metrics = evaluate_split(x, y, a, ~random_test, random_test, n_actions)

    # Action-held-out split: last action is absent from training.
    # This tests whether a one-hot action model can transfer to unseen actions.
    action_ids = a.argmax(axis=1)
    held_action = n_actions - 1
    train_mask = action_ids != held_action
    test_mask = action_ids == held_action

    held_metrics = evaluate_split(x, y, a, train_mask, test_mask, n_actions)

    return {
        "seed": seed,
        "random_split": random_metrics,
        "held_out_action_split": held_metrics,
    }


def aggregate(seed_results: list[dict], split_name: str) -> dict[str, dict[str, float]]:
    methods = seed_results[0][split_name].keys()
    out: dict[str, dict[str, float]] = {}
    for method in methods:
        rows = [r[split_name][method] for r in seed_results]
        out[method] = {
            metric: {
                "mean": float(np.mean([row[metric] for row in rows])),
                "std": float(np.std([row[metric] for row in rows])),
            }
            for metric in rows[0].keys()
        }
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--actions", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("action_conditioning_results.json"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seeds = list(range(42, 42 + args.seeds))
    results = [run_seed(seed, args.n, args.dim, args.actions) for seed in seeds]

    report = {
        "config": {
            "seeds": seeds,
            "n_per_seed": args.n,
            "dim": args.dim,
            "n_actions": args.actions,
            "test_ratio": 0.2,
            "ridge_alpha": 1.0,
        },
        "random_split_aggregate": aggregate(results, "random_split"),
        "held_out_action_aggregate": aggregate(results, "held_out_action_split"),
        "per_seed": results,
        "interpretation": [
            "Synthetic data contain a persistent state component and an action-specific transition component.",
            "A state-only predictor can recover the persistent component but must average over unseen action branches.",
            "An action-conditioned predictor should improve when the same action semantics are present at train and test.",
            "Held-out actions expose an encoder/action-space coverage problem: one-hot action conditioning cannot invent an unseen action effect.",
            "This is a controlled identifiability smoke test, not evidence that a large JEPA model generalizes.",
        ],
    }

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["random_split_aggregate"], ensure_ascii=False, indent=2))
    print(json.dumps(report["held_out_action_aggregate"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
