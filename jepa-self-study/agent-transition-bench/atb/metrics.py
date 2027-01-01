"""Numerical metrics: cosine, variance ratio, hit@k, bootstrap CI, AUC/ECE/Brier, correlation.

Adapted from jepa_memory_baseline_audit.py (l2 normalize, cosine, variance_ratio,
hit_at_k, paired bootstrap) and jepa_action_conditioning_experiment.py (MSE,
cosine, hit@k). Rewritten for the atb package; no import of parent scripts.

Only NumPy + stdlib. All randomness takes an explicit seed.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# Basic vector / similarity metrics
# --------------------------------------------------------------------------- #

def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return l2_normalize(a) @ l2_normalize(b).T


def pair_cosine(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    if len(pred) == 0 or len(target) == 0:
        return np.zeros(0, dtype=np.float64)
    return np.sum(l2_normalize(pred) * l2_normalize(target), axis=1)


def cosine_mean(pred: np.ndarray, target: np.ndarray) -> float:
    if len(pred) == 0:
        return float("nan")
    return float(np.mean(pair_cosine(pred, target)))


def mse(pred: np.ndarray, target: np.ndarray) -> float:
    if len(pred) == 0:
        return float("nan")
    return float(np.mean((pred - target) ** 2))


def variance_ratio(pred: np.ndarray, target: np.ndarray) -> float:
    """Var(pred) / Var(target). NaN when target variance is near zero."""
    if len(pred) == 0 or len(target) == 0:
        return float("nan")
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
    """Fraction of queries whose true target index is in top-k cosine candidates.

    Returns NaN for empty query set or empty candidate bank.
    """
    if len(queries) == 0 or candidate_bank.shape[0] == 0:
        return float("nan")
    k = min(k, candidate_bank.shape[0])
    sims = cosine_matrix(queries, candidate_bank)
    top_idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    matches = np.any(top_idx == true_index[:, None], axis=1)
    return float(np.mean(matches))


# --------------------------------------------------------------------------- #
# Bootstrap confidence intervals (paired row-level or group-level)
# --------------------------------------------------------------------------- #

def bootstrap_mean_diff(
    a: np.ndarray,
    b: np.ndarray,
    groups: Optional[np.ndarray],
    n_resamples: int,
    seed: int,
) -> dict[str, object]:
    """Paired bootstrap for mean(a) - mean(b).

    If ``groups`` is supplied, resample unique groups and gather all rows in
    each selected group (cluster bootstrap). Otherwise resample rows.
    Returns NaN fields when the sample is empty.
    """
    n = len(a)
    if n == 0:
        return {
            "diff": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "resamples": int(n_resamples),
            "unit": "group" if groups is not None else "pair",
            "note": "empty sample; CI undefined",
        }

    rng = np.random.default_rng(seed)
    diff = a - b

    if groups is not None:
        unique_groups = np.unique(groups)
        group_to_rows = {g: np.where(groups == g)[0] for g in unique_groups}
        g_count = len(unique_groups)
        draws = rng.integers(0, g_count, size=(n_resamples, g_count))
        means = np.empty(n_resamples)
        for i, chosen in enumerate(draws):
            rows = np.concatenate([group_to_rows[unique_groups[j]] for j in chosen])
            means[i] = float(np.mean(diff[rows]))
        unit = "group"
    else:
        idx = rng.integers(0, n, size=(n_resamples, n))
        means = np.mean(diff[idx], axis=1)
        unit = "pair"

    return {
        "diff": float(np.mean(diff)),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "resamples": int(n_resamples),
        "unit": unit,
    }


def bootstrap_mean(
    values: np.ndarray,
    groups: Optional[np.ndarray],
    n_resamples: int,
    seed: int,
) -> dict[str, object]:
    """Bootstrap CI for a scalar per-row metric (e.g. success rate)."""
    n = len(values)
    if n == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "resamples": int(n_resamples),
            "unit": "group" if groups is not None else "row",
        }
    rng = np.random.default_rng(seed)
    if groups is not None:
        unique_groups = np.unique(groups)
        group_to_rows = {g: np.where(groups == g)[0] for g in unique_groups}
        g_count = len(unique_groups)
        draws = rng.integers(0, g_count, size=(n_resamples, g_count))
        means = np.empty(n_resamples)
        for i, chosen in enumerate(draws):
            rows = np.concatenate([group_to_rows[unique_groups[j]] for j in chosen])
            means[i] = float(np.mean(values[rows]))
        unit = "group"
    else:
        idx = rng.integers(0, n, size=(n_resamples, n))
        means = np.mean(values[idx], axis=1)
        unit = "row"
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "resamples": int(n_resamples),
        "unit": unit,
    }


# --------------------------------------------------------------------------- #
# Classification calibration metrics (P3) — hand-written, no sklearn
# --------------------------------------------------------------------------- #

def auc_roc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUC-ROC. NaN if fewer than one positive or one negative.

    Uses the Mann-Whitney U formulation; ties receive 0.5 credit.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if len(scores) == 0:
        return float("nan")
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # For each positive, count negatives it outranks; ties 0.5.
    wins = 0.0
    for p in pos:
        wins += np.sum(neg < p) + 0.5 * np.sum(neg == p)
    return float(wins / (len(pos) * len(neg)))


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean squared error between predicted probability and binary label."""
    if len(probs) == 0:
        return float("nan")
    return float(np.mean((probs - labels) ** 2))


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> dict[str, object]:
    """ECE with equal-width bins on [0, 1]. Returns ECE and per-bin detail."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if len(probs) == 0:
        return {"ece": float("nan"), "bins": [], "n": 0}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, object]] = []
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        count = int(mask.sum())
        if count == 0:
            bins.append({"bin": i, "lo": float(lo), "hi": float(hi), "count": 0,
                         "mean_prob": float("nan"), "pos_rate": float("nan")})
            continue
        mean_prob = float(np.mean(probs[mask]))
        pos_rate = float(np.mean(labels[mask]))
        ece += (count / n) * abs(mean_prob - pos_rate)
        bins.append({"bin": i, "lo": float(lo), "hi": float(hi), "count": count,
                     "mean_prob": mean_prob, "pos_rate": pos_rate})
    return {"ece": float(ece), "bins": bins, "n": n}


# --------------------------------------------------------------------------- #
# Correlation (P2) — Pearson and Spearman via NumPy ranks
# --------------------------------------------------------------------------- #

def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(xc, yc) / denom)


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks for ties (NumPy-only)."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_vals = values[order]
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    return pearson(_rankdata(x), _rankdata(y))


def safe_div(numer: float, denom: float) -> float:
    if denom is None or math.isnan(denom) or denom <= 0:
        return float("nan")
    return numer / denom
