"""Baseline predictors and feature encoders.

Adapted from jepa_memory_baseline_audit.py (identity/global_mean/source-kNN/
closed-form Ridge, standardize) and jepa_action_conditioning_experiment.py
(standardized Ridge, action one-hot conditioning). Rewritten for atb.

Only NumPy + stdlib.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


# --------------------------------------------------------------------------- #
# Standardization (fit on train, apply to test)
# --------------------------------------------------------------------------- #

def standardize_fit(x: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    return mean, np.maximum(std, eps)


def apply_standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


# --------------------------------------------------------------------------- #
# Predictors
# --------------------------------------------------------------------------- #

def ridge_fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Closed-form multi-output Ridge regression, standardized internally."""
    if len(x_train) == 0:
        raise ValueError("Ridge: empty training set")
    x_mean, x_std = standardize_fit(x_train)
    y_mean, y_std = standardize_fit(y_train)
    xtr = apply_standardize(x_train, x_mean, x_std)
    ytr = apply_standardize(y_train, y_mean, y_std)
    xte = apply_standardize(x_test, x_mean, x_std)
    d = xtr.shape[1]
    gram = xtr.T @ xtr + alpha * np.eye(d)
    coef = np.linalg.solve(gram, xtr.T @ ytr)
    pred = xte @ coef
    return pred * y_std + y_mean


def knn_conditional_mean(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """Mean target of k nearest training sources by cosine similarity."""
    if len(x_train) == 0:
        raise ValueError("kNN: empty training set")
    k = min(k, len(x_train))
    from .metrics import cosine_matrix
    sims = cosine_matrix(x_test, x_train)
    nearest = np.argsort(-sims, axis=1)[:, :k]
    return np.mean(y_train[nearest], axis=1)


def global_mean_predict(y_train: np.ndarray, n_test: int) -> np.ndarray:
    return np.repeat(np.mean(y_train, axis=0, keepdims=True), n_test, axis=0)


# --------------------------------------------------------------------------- #
# Feature encoders: action / tool / relation type one-hot
# --------------------------------------------------------------------------- #

def fit_onehot(values: list[Optional[str]], fallback: str = "none") -> dict[str, int]:
    """Build a stable vocabulary mapping from observed string values."""
    vocab: dict[str, int] = {}
    for v in values:
        key = str(v) if v is not None else fallback
        if key not in vocab:
            vocab[key] = len(vocab)
    return vocab


def encode_onehot(values: list[Optional[str]], vocab: dict[str, int], fallback: str = "none") -> np.ndarray:
    width = len(vocab)
    out = np.zeros((len(values), width), dtype=np.float64)
    for i, v in enumerate(values):
        key = str(v) if v is not None else fallback
        idx = vocab.get(key)
        if idx is not None:
            out[i, idx] = 1.0
    return out


def encode_action_feature(
    actions: list[dict[str, object]],
    train_actions: Optional[list[dict[str, object]]] = None,
) -> np.ndarray:
    """Combine action name, tool name, relation type into one-hot blocks.

    Each action dict may carry keys: ``name``, ``tool``, ``relation_type``.
    Unseen category values at test time produce an all-zero block (this is the
    documented one-hot coverage boundary, surfaced honestly in P1 held-out
    splits).
    """
    if train_actions is None:
        train_actions = actions
    name_vocab = fit_onehot([a.get("name") for a in train_actions])
    tool_vocab = fit_onehot([a.get("tool") for a in train_actions])
    rel_vocab = fit_onehot([a.get("relation_type") for a in train_actions])

    blocks = [
        encode_onehot([a.get("name") for a in actions], name_vocab),
        encode_onehot([a.get("tool") for a in actions], tool_vocab),
        encode_onehot([a.get("relation_type") for a in actions], rel_vocab),
    ]
    return np.concatenate(blocks, axis=1)
