"""P7: real Agent trajectory ingestion layer (NumPy-only, offline).

This module parses JSONL step records exported from an Agent system, validates
pre-computed state / next-state vectors, fits action one-hot features on the
training trajectories only, splits by trajectory (default, leakage-safe) or
by time, and runs a P2b-style teacher-forced action-conditioned evaluation.

Honesty boundaries (enforced in code and reports):

* No external model is called, no local inference runs, and no embedding is
  generated here. Rows without a pre-computed vector are recorded with an
  explicit reason; a dataset with no usable vector at all raises
  :class:`MissingVectorError`.
* Evaluation is teacher-forced on recorded action sequences
  (``teacher_forced=True``, ``closed_loop=False``): this is not autonomous
  planning or closed-loop control.
* If a dataset carries only scalar ``success`` / ``reward`` labels and no
  vectors, only label / risk statistics are reported; no state world model is
  claimed to be trained.
* Built-in fixtures and templates are synthetic; they are never described as
  real trajectories.

Only NumPy + stdlib. No network, no torch / pandas / scipy / sklearn.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from . import baselines, metrics, reporting
from . import p5_neural_jepa as p5

# --------------------------------------------------------------------------- #
# Schema: accepted field aliases
# --------------------------------------------------------------------------- #

TRAJ_ID_KEYS = ("trajectory_id", "traj_id", "session_id", "group_id")
STEP_KEYS = ("step", "index", "t", "step_index")
TIMESTAMP_KEYS = ("timestamp", "time", "ts")
STATE_KEYS = (
    "state_vector", "observation_vector", "embedding",
    "state", "observation", "source",
)
NEXT_KEYS = (
    "next_state_vector", "next_observation_vector", "next_state",
    "next_observation", "state_after", "target",
)
ACTION_NAME_KEYS = ("action", "action_name", "name")
TOOL_KEYS = ("tool", "tool_name")
RELATION_KEYS = ("relation_type", "relation")
PARAM_KEYS = ("action_params", "tool_params", "params")
RESULT_KEYS = ("tool_result", "result")
ERROR_KEYS = ("error",)
SUCCESS_KEYS = ("success", "outcome")
REWARD_KEYS = ("reward",)

OPTIONAL_FIELD_KEYS: dict[str, tuple[str, ...]] = {
    "timestamp": TIMESTAMP_KEYS,
    "action_name": ACTION_NAME_KEYS,
    "tool": TOOL_KEYS,
    "action_params": PARAM_KEYS,
    "tool_result": RESULT_KEYS,
    "error": ERROR_KEYS,
    "success": SUCCESS_KEYS,
    "reward": REWARD_KEYS,
}


class TrajectorySchemaError(Exception):
    """Schema-level problem with an attached stable error code."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


class MissingVectorError(TrajectorySchemaError):
    """Raised when no pre-computed vector is available and none can be produced.

    The package never calls an external model and never runs local inference
    to synthesize embeddings; an offline embedding file or pre-computed vector
    column must be supplied.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, "NO_PRECOMPUTED_VECTOR")


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #

def _pick(row: dict[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _as_vector(raw: Any) -> Optional[np.ndarray]:
    """Return a finite 1-D float64 array, or None if invalid."""
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def _parse_success(raw: Any) -> Optional[bool]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if math.isnan(float(raw)):
            return None
        return float(raw) >= 0.5
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes", "success", "succeeded"):
            return True
        if low in ("false", "0", "no", "failure", "failed"):
            return False
    return None


def _parse_reward(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if np.isfinite(val) else None


def _action_of(row: dict[str, Any]) -> dict[str, Optional[str]]:
    name = _pick(row, ACTION_NAME_KEYS)
    tool = _pick(row, TOOL_KEYS)
    rel = _pick(row, RELATION_KEYS)
    return {
        "name": None if name is None else str(name),
        "tool": None if tool is None else str(tool),
        "relation_type": None if rel is None else str(rel),
    }


def _drop(dropped: list[dict[str, Any]], line_no: int, reason: str, detail: str) -> None:
    dropped.append({"line_no": line_no, "reason": reason, "detail": detail})


def parse_records(source: Any) -> dict[str, Any]:
    """Parse JSONL text, a path, or a list of raw rows (dict / JSON string).

    Returns a dict with:

    * ``records``: validated vector transition records.
    * ``label_records``: rows carrying success / reward but no usable vector
      (kept for label-only statistics; never used to train a state model).
    * ``dropped``: rejected rows with stable reasons; parsing never crashes on
      a bad line.
    * ``vector_dim``: common vector dimension, or None.
    * ``missing_field_counts``: optional-field absence counts among accepted
      vector records.
    """
    lines: list[Any] = []
    if isinstance(source, (str, Path)):
        path = Path(source)
        with path.open("r", encoding="utf-8") as fh:
            lines = [line.rstrip("\n") for line in fh]
    elif isinstance(source, list):
        lines = list(source)
    else:
        raise TrajectorySchemaError("source must be a path, JSONL text list, or row list",
                                    "BAD_SOURCE")

    records: list[dict[str, Any]] = []
    label_records: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    vector_dim: Optional[int] = None
    missing_counts: dict[str, int] = {k: 0 for k in OPTIONAL_FIELD_KEYS}

    for line_no, raw_line in enumerate(lines, start=1):
        if isinstance(raw_line, str):
            text = raw_line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                _drop(dropped, line_no, "bad_json", f"JSON decode failed: {exc.msg}")
                continue
        else:
            row = raw_line

        if not isinstance(row, dict):
            _drop(dropped, line_no, "not_object", "row is not a JSON object")
            continue

        traj_id = _pick(row, TRAJ_ID_KEYS)
        if traj_id is None:
            _drop(dropped, line_no, "missing_trajectory_id",
                  "none of " + "/".join(TRAJ_ID_KEYS) + " present")
            continue
        traj_id = str(traj_id)

        action = _action_of(row)
        success = _parse_success(_pick(row, SUCCESS_KEYS))
        reward = _parse_reward(_pick(row, REWARD_KEYS))
        label_row: dict[str, Any] = {
            "trajectory_id": traj_id,
            "action": action,
            "success": success,
            "reward": reward,
            "line_no": line_no,
        }

        state_raw = _pick(row, STATE_KEYS)
        next_raw = _pick(row, NEXT_KEYS)

        # Label-only rows: keep for statistics when no vector column exists.
        if state_raw is None and (success is not None or reward is not None):
            label_records.append(label_row)
            _drop(dropped, line_no, "missing_state_vector",
                  "no pre-computed state/observation/embedding vector; "
                  "offline embedding file required, no model inference run")
            continue
        if state_raw is None:
            _drop(dropped, line_no, "missing_state_vector",
                  "no pre-computed state/observation/embedding vector; "
                  "offline embedding file required, no model inference run")
            continue

        state = _as_vector(state_raw)
        if state is None:
            if isinstance(state_raw, str):
                _drop(dropped, line_no, "text_only_no_vector",
                      "observation is plain text; this package does not embed text")
            else:
                _drop(dropped, line_no, "vector_not_numeric",
                      "state vector missing, non-numeric, non-1-D, or non-finite")
            continue

        if next_raw is None:
            _drop(dropped, line_no, "missing_next_vector",
                  "none of " + "/".join(NEXT_KEYS) + " present")
            continue
        nxt = _as_vector(next_raw)
        if nxt is None:
            _drop(dropped, line_no, "vector_not_numeric",
                  "next-state vector non-numeric, non-1-D, or non-finite")
            continue
        if state.shape != nxt.shape:
            _drop(dropped, line_no, "dimension_mismatch",
                  f"state dim {state.shape[0]} != next dim {nxt.shape[0]}")
            continue

        if vector_dim is None:
            vector_dim = int(state.shape[0])
        elif vector_dim != int(state.shape[0]):
            _drop(dropped, line_no, "dimension_mismatch",
                  f"row dim {state.shape[0]} != established dim {vector_dim}")
            continue

        step_raw = _pick(row, STEP_KEYS)
        step: Optional[int]
        try:
            step = int(step_raw) if step_raw is not None else None
        except (TypeError, ValueError):
            step = None
        timestamp = _pick(row, TIMESTAMP_KEYS)
        record: dict[str, Any] = {
            "trajectory_id": traj_id,
            "step": step,
            "timestamp": None if timestamp is None else str(timestamp),
            "state": state,
            "next_state": nxt,
            "action": action,
            "action_params": _pick(row, PARAM_KEYS),
            "tool_result": _pick(row, RESULT_KEYS),
            "error": _pick(row, ERROR_KEYS),
            "success": success,
            "reward": reward,
            "line_no": line_no,
        }
        records.append(record)

        for field, keys in OPTIONAL_FIELD_KEYS.items():
            if _pick(row, keys) is None:
                missing_counts[field] += 1

    dropped_by_reason: dict[str, int] = {}
    for entry in dropped:
        dropped_by_reason[entry["reason"]] = dropped_by_reason.get(entry["reason"], 0) + 1

    return {
        "records": records,
        "label_records": label_records,
        "dropped": dropped,
        "dropped_by_reason": dropped_by_reason,
        "vector_dim": vector_dim,
        "missing_field_counts": missing_counts,
    }


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #

def _sort_key(rec: dict[str, Any]) -> tuple[str, int, int]:
    return (
        rec["timestamp"] or "",
        rec["step"] if rec["step"] is not None else 10 ** 9,
        rec["line_no"],
    )


def split_records(
    records: list[dict[str, Any]],
    mode: str,
    test_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Split records; default ``group`` keeps whole trajectories on one side.

    ``time`` sorts by timestamp / step / line and puts the latest rows in test;
    trajectories may be split across sides (documented in the report).
    """
    if not records:
        raise TrajectorySchemaError("no records to split", "EMPTY_DATASET")
    rng = np.random.default_rng(seed)
    split_info: dict[str, Any] = {"mode": mode, "test_ratio": test_ratio}

    if mode == "group":
        traj_ids = sorted({r["trajectory_id"] for r in records})
        rng.shuffle(traj_ids)
        n_test = int(round(len(traj_ids) * test_ratio))
        if len(traj_ids) > 1 and n_test == 0:
            n_test = 1
        test_ids = set(traj_ids[:n_test])
        train = [r for r in records if r["trajectory_id"] not in test_ids]
        test = [r for r in records if r["trajectory_id"] in test_ids]
        split_info["n_train_trajectories"] = len(traj_ids) - n_test
        split_info["n_test_trajectories"] = n_test
        split_info["trajectories_may_be_split"] = False
    elif mode == "time":
        order = sorted(range(len(records)), key=lambda i: _sort_key(records[i]))
        n_test = int(round(len(records) * test_ratio))
        if len(records) > 1 and n_test == 0:
            n_test = 1
        test_idx = set(order[len(order) - n_test:])
        train = [r for i, r in enumerate(records) if i not in test_idx]
        test = [r for i, r in enumerate(records) if i in test_idx]
        split_info["trajectories_may_be_split"] = True
        split_info["note"] = ("Time split orders rows by timestamp/step; it does not "
                              "guarantee each trajectory stays on one side.")
    else:
        raise TrajectorySchemaError(f"unknown split mode {mode!r}", "BAD_SPLIT_MODE")

    if not train or not test:
        raise TrajectorySchemaError(
            f"split {mode}: empty train={len(train)} test={len(test)}", "EMPTY_SPLIT")
    return train, test, split_info


# --------------------------------------------------------------------------- #
# Arrays, action features, unseen markers
# --------------------------------------------------------------------------- #

def _arrays(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "states": np.stack([r["state"] for r in records]),
        "nexts": np.stack([r["next_state"] for r in records]),
        "actions": [r["action"] for r in records],
        "traj": np.array([r["trajectory_id"] for r in records]),
        "flat": np.arange(len(records)),
    }


def _unseen_marks(records: list[dict[str, Any]], train_actions: list[dict[str, Any]]) -> dict[str, int]:
    train_names = {a["name"] for a in train_actions}
    train_tools = {a["tool"] for a in train_actions}
    unseen_action = sum(1 for r in records if r["action"]["name"] not in train_names)
    unseen_tool = sum(1 for r in records if r["action"]["tool"] not in train_tools)
    return {"test_unseen_action_count": unseen_action, "test_unseen_tool_count": unseen_tool}


# --------------------------------------------------------------------------- #
# Ridge predictor (batch + single-row rollout reuse)
# --------------------------------------------------------------------------- #

class _ActionRidge:
    """Standardized closed-form Ridge fitted once; predicts single rows."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.coef: Optional[np.ndarray] = None
        self.x_mean = self.x_std = self.y_mean = self.y_std = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x_mean, self.x_std = baselines.standardize_fit(x)
        self.y_mean, self.y_std = baselines.standardize_fit(y)
        xtr = baselines.apply_standardize(x, self.x_mean, self.x_std)
        ytr = baselines.apply_standardize(y, self.y_mean, self.y_std)
        d = xtr.shape[1]
        gram = xtr.T @ xtr + self.alpha * np.eye(d)
        self.coef = np.linalg.solve(gram, xtr.T @ ytr)

    def predict(self, x: np.ndarray) -> np.ndarray:
        xte = baselines.apply_standardize(x, self.x_mean, self.x_std)
        return (xte @ self.coef) * self.y_std + self.y_mean


# --------------------------------------------------------------------------- #
# Single-step evaluation (P2b-style baselines)
# --------------------------------------------------------------------------- #

def _single_step(
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    ridge_alpha: float,
    knn_k: int,
    bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    tr = _arrays(train)
    te = _arrays(test)
    feat_tr = baselines.encode_action_feature(tr["actions"], tr["actions"])
    feat_te = baselines.encode_action_feature(te["actions"], tr["actions"])

    methods: dict[str, np.ndarray] = {
        "global_mean": baselines.global_mean_predict(tr["nexts"], len(te["nexts"])),
        "identity": te["states"],
        "state_only_ridge": baselines.ridge_fit_predict(
            tr["states"], tr["nexts"], te["states"], ridge_alpha),
        "state_only_knn": baselines.knn_conditional_mean(
            tr["states"], tr["nexts"], te["states"], knn_k),
        "action_ridge": baselines.ridge_fit_predict(
            np.concatenate([tr["states"], feat_tr], axis=1), tr["nexts"],
            np.concatenate([te["states"], feat_te], axis=1), ridge_alpha),
        "action_knn": baselines.knn_conditional_mean(
            np.concatenate([tr["states"], feat_tr], axis=1), tr["nexts"],
            np.concatenate([te["states"], feat_te], axis=1), knn_k),
    }

    def block(pred: np.ndarray) -> dict[str, float]:
        return {
            "mse": metrics.mse(pred, te["nexts"]),
            "cosine": metrics.cosine_mean(pred, te["nexts"]),
            "hit_at_5": metrics.hit_at_k(pred, te["nexts"], te["flat"], k=5),
        }

    results = {name: block(pred) for name, pred in methods.items()}

    cos_action = metrics.pair_cosine(methods["action_ridge"], te["nexts"])
    cos_state = metrics.pair_cosine(methods["state_only_ridge"], te["nexts"])
    boot_traj = metrics.bootstrap_mean_diff(cos_action, cos_state, te["traj"], bootstrap, seed)
    boot_traj["unit"] = "trajectory"
    boot_traj["note"] = ("Primary bootstrap unit: whole trajectories resampled; "
                         "steps inside a trajectory are correlated.")
    boot_row = metrics.bootstrap_mean_diff(cos_action, cos_state, None, bootstrap, seed + 7)
    boot_row["unit"] = "row_auxiliary"
    boot_row["note"] = "Auxiliary row-level bootstrap; secondary to trajectory resampling."

    return {
        "single_step": results,
        "bootstrap_trajectory": boot_traj,
        "bootstrap_row_auxiliary": boot_row,
        "feature_widths": {
            "state_dim": int(tr["states"].shape[1]),
            "action_feature_dim": int(feat_tr.shape[1]),
            "action_feature_blocks": ["name", "tool", "relation_type"],
        },
        "n_train": len(train),
        "n_test": len(test),
    }


# --------------------------------------------------------------------------- #
# Teacher-forced rollout (recorded actions; state autoregresses)
# --------------------------------------------------------------------------- #

def _rollout(
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    ridge_alpha: float,
    horizon: int,
) -> list[dict[str, Any]]:
    tr = _arrays(train)
    train_actions = tr["actions"]
    feat_tr = baselines.encode_action_feature(train_actions, train_actions)
    ridge = _ActionRidge(ridge_alpha)
    ridge.fit(np.concatenate([tr["states"], feat_tr], axis=1), tr["nexts"])

    bank = _arrays(test)["nexts"]
    by_traj: dict[str, list[dict[str, Any]]] = {}
    for rec in test:
        by_traj.setdefault(rec["trajectory_id"], []).append(rec)
    for group in by_traj.values():
        group.sort(key=_sort_key)

    max_len = max((len(g) for g in by_traj.values()), default=0)
    horizon = min(horizon, max_len)
    curve: list[dict[str, Any]] = []

    for h in range(1, horizon + 1):
        mse_h, cos_h, multi_hits, path_hits = [], [], [], []
        for traj_id, group in by_traj.items():
            state = group[0]["state"].copy()
            history: list[np.ndarray] = [state]
            for hop in range(min(h, len(group))):
                feat = baselines.encode_action_feature(
                    [group[hop]["action"]], train_actions)[0]
                x_in = np.concatenate([state, feat])[None, :]
                state = ridge.predict(x_in)[0]
                history.append(state)
            target_rec = group[min(h - 1, len(group) - 1)]
            target = target_rec["next_state"]
            mse_h.append(float(np.mean((state - target) ** 2)))
            cos_h.append(float(np.sum(
                metrics.l2_normalize(state[None, :]) *
                metrics.l2_normalize(target[None, :]))))
            true_idx = np.array([target_rec["line_no"]])
            # Candidate bank uses flat test indices; match target record by id.
            te_flat = {r["line_no"]: i for i, r in enumerate(test)}
            multi_hits.append(metrics.hit_at_k(
                state[None, :], bank, np.array([te_flat[target_rec["line_no"]]]), k=5) >= 0.5)
            path_ok = True
            for hop, predicted in enumerate(history[1:]):
                tgt = group[hop]["next_state"]
                c = float(np.sum(
                    metrics.l2_normalize(predicted[None, :]) *
                    metrics.l2_normalize(tgt[None, :])))
                if c < 0.5:
                    path_ok = False
            path_hits.append(path_ok)
        curve.append({
            "horizon": h,
            "mse": float(np.mean(mse_h)) if mse_h else float("nan"),
            "cosine": float(np.mean(cos_h)) if cos_h else float("nan"),
            "multi_hop_hit_at_5": float(np.mean(multi_hits)) if multi_hits else float("nan"),
            "path_hit_rate": float(np.mean(path_hits)) if path_hits else float("nan"),
        })
    return curve


# --------------------------------------------------------------------------- #
# Label-only statistics (no state world model claimed)
# --------------------------------------------------------------------------- #

def _label_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in records if r.get("success") is not None or r.get("reward") is not None]
    n = len(rows)
    successes = [1.0 if r["success"] else 0.0 for r in rows if r["success"] is not None]
    rewards = [r["reward"] for r in rows if r["reward"] is not None]
    by_tool: dict[str, dict[str, int]] = {}
    for r in rows:
        tool = r["action"].get("tool") or "none"
        bucket = by_tool.setdefault(tool, {"n": 0, "success": 0})
        bucket["n"] += 1
        if r["success"]:
            bucket["success"] += 1
    tool_success = {
        tool: {"n": b["n"], "success_rate": b["success"] / b["n"] if b["n"] else float("nan")}
        for tool, b in sorted(by_tool.items())
    }
    return {
        "n_label_rows": n,
        "n_with_success": len(successes),
        "n_with_reward": len(rewards),
        "success_rate": float(np.mean(successes)) if successes else None,
        "reward_mean": float(np.mean(rewards)) if rewards else None,
        "reward_std": float(np.std(rewards)) if rewards else None,
        "reward_min": float(np.min(rewards)) if rewards else None,
        "reward_max": float(np.max(rewards)) if rewards else None,
        "success_rate_by_tool": tool_success,
        "label_only_world_model_trained": False,
        "note": ("Scalar reward/success statistics only; no state transition model or "
                 "world model is trained from label-only data."),
    }


# --------------------------------------------------------------------------- #
# Optional P5-style mini JEPA trained on cached P7 vectors
# --------------------------------------------------------------------------- #

NEURAL_MIN_TRAIN = 4
NEURAL_MIN_TEST = 2
NEURAL_MIN_DIM = 2

NEURAL_SKIP_CODES: dict[str, str] = {
    "NEURAL_DISABLED_BY_FLAG": (
        "Mini JEPA training disabled; pass --train-neural-jepa to train on cached vectors."),
    "LABEL_ONLY_NO_VECTOR": (
        "Label-only dataset: no state/next-state vectors; a state world model cannot be trained."),
    "INSUFFICIENT_TRAIN_ROWS": "Training rows below the minimum for a mini encoder.",
    "INSUFFICIENT_TEST_ROWS": "Test rows below the minimum for evaluation.",
    "DIMENSION_TOO_SMALL": "Vector dimension below the minimum required by the mini encoder.",
    "TRAINING_ERROR": "Mini encoder training raised an exception; metrics are null.",
}

NEURAL_METRIC_KEYS = (
    "train_loss_tail", "mse", "cosine", "var_ratio",
    "eff_rank", "probe_r2", "hit_at_5",
)


def _neural_skip_code(train: list[dict[str, Any]], test: list[dict[str, Any]]) -> Optional[str]:
    if len(train) < NEURAL_MIN_TRAIN:
        return "INSUFFICIENT_TRAIN_ROWS"
    if len(test) < NEURAL_MIN_TEST:
        return "INSUFFICIENT_TEST_ROWS"
    if train[0]["state"].shape[0] < NEURAL_MIN_DIM:
        return "DIMENSION_TOO_SMALL"
    return None


def _train_neural_one_seed(
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    feat_tr: np.ndarray,
    feat_te: np.ndarray,
    seed: int,
    ncfg: dict[str, Any],
) -> dict[str, float]:
    """Train a P5-style encoder / EMA target / action-conditioned predictor.

    Reuses P5 parameter init, encoder, predictor, EMA update, Adam, and
    participation-ratio / probe helpers. Inputs are cached P7 transition
    vectors; no synthetic generator is involved.
    """
    tr = _arrays(train)
    te = _arrays(test)
    o0_tr, o1_tr = tr["states"], tr["nexts"]
    o0_te, o1_te = te["states"], te["nexts"]
    o_dim = o0_tr.shape[1]
    a_dim = feat_tr.shape[1]
    z_dim = min(ncfg["z_dim"], o_dim - 1)

    rng = np.random.default_rng(seed + 500)
    params = p5._init_params(rng, o_dim, z_dim, a_dim, ncfg["hidden"], True)
    target = p5._init_target(params)  # stop-gradient copies; never optimized
    opt = p5._Adam(params, ncfg["lr"], ncfg["grad_clip"])

    n_tr = len(o0_tr)
    batch = min(ncfg["batch"], n_tr)
    losses: list[float] = []
    for _ in range(ncfg["steps"]):
        bi = rng.choice(n_tr, size=batch, replace=(n_tr < batch))
        o0, o1 = o0_tr[bi], o1_tr[bi]
        a_b = feat_tr[bi]

        _, z0 = p5._encoder(o0, params)
        _, z1t = p5._encoder(o1, target)
        x = np.concatenate([z0, a_b], axis=1)
        h_pre, h, pred = p5._predictor(x, params)

        n, dz = pred.shape
        mse_grad = 2.0 * (pred - z1t) / (n * dz)
        losses.append(float(((pred - z1t) ** 2).mean()))

        grads: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in params.items()}
        grads["P_W2"] = h.T @ mse_grad
        grads["P_b2"] = mse_grad.sum(axis=0)
        dh = mse_grad @ params["P_W2"].T
        dh[h_pre <= 0] = 0.0
        grads["P_W1"] = x.T @ dh
        grads["P_b1"] = dh.sum(axis=0)
        dx = dh @ params["P_W1"].T
        dz = dx[:, :z_dim]
        d_pre = dz * (1.0 - z0 ** 2)
        grads["E_W"] = o0.T @ d_pre
        grads["E_b"] = d_pre.sum(axis=0)

        opt.step(params, grads)
        p5._ema_update(target, params, ncfg["ema_tau"])

    _, z0_tr = p5._encoder(o0_tr, params)
    _, z0_te = p5._encoder(o0_te, params)
    _, z1t_te = p5._encoder(o1_te, target)
    x_te = np.concatenate([z0_te, feat_te], axis=1)
    _, _, pred = p5._predictor(x_te, params)

    metrics_out: dict[str, float] = {
        "mse": metrics.mse(pred, z1t_te),
        "cosine": metrics.cosine_mean(pred, z1t_te),
        "var_ratio": metrics.variance_ratio(pred, z1t_te),
        "eff_rank": p5.participation_ratio(pred),
        "probe_r2": p5.linear_probe_r2(z0_tr, o1_tr, z0_te, o1_te),
        "hit_at_5": metrics.hit_at_k(pred, z1t_te, np.arange(len(z1t_te)), k=5),
    }
    tail = losses[-max(1, ncfg["steps"] // 10):]
    metrics_out["train_loss_tail"] = float(np.mean(tail))
    return metrics_out


def _aggregate_neural(entries: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    ok = [e["metrics"] for e in entries if e.get("metrics") is not None]
    if not ok:
        return None
    out: dict[str, Any] = {}
    for key in NEURAL_METRIC_KEYS:
        vals = np.array([m[key] for m in ok], dtype=np.float64)
        vals = vals[~np.isnan(vals)]
        out[key] = {
            "mean": float(np.mean(vals)) if len(vals) else float("nan"),
            "std": float(np.std(vals)) if len(vals) else float("nan"),
        }
    return out


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

def _aggregate(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    methods = sorted(per_seed[0]["single_step"].keys())
    metrics_names = ("mse", "cosine", "hit_at_5")
    out: dict[str, Any] = {}
    for method in methods:
        out[method] = {}
        for name in metrics_names:
            vals = np.array([s["single_step"][method][name] for s in per_seed], dtype=float)
            out[method][name] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def _aggregate_curve(per_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not per_seed:
        return []
    horizons = len(per_seed[0]["rollout"])
    curve: list[dict[str, Any]] = []
    for h in range(horizons):
        entry: dict[str, Any] = {"horizon": h + 1}
        for key in ("mse", "cosine", "multi_hop_hit_at_5", "path_hit_rate"):
            vals = np.array([s["rollout"][h][key] for s in per_seed], dtype=float)
            entry[key] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals))}
        curve.append(entry)
    return curve


# --------------------------------------------------------------------------- #
# Fixture (built-in; synthetic, explicitly marked non-real)
# --------------------------------------------------------------------------- #

def _build_fixture() -> list[Any]:
    rng = np.random.default_rng(7)
    rows: list[Any] = []

    def vec(scale: float = 1.0) -> list[float]:
        return [round(float(v), 5) for v in rng.normal(scale=scale, size=4)]

    # Trajectory A: three transitions, action search / tool web.
    for step in range(3):
        rows.append({
            "trajectory_id": "fixture_traj_a",
            "step": step,
            "timestamp": f"2026-12-27T09:{10 + step:02d}:00Z",
            "state_vector": vec(),
            "next_state_vector": vec(),
            "action": "search",
            "tool": "web",
            "relation_type": "query",
            "action_params": {"query": "demo"},
            "tool_result": "ok",
            "success": step >= 1,
            "reward": 0.2 * step,
        })
    # Trajectory B: two transitions, action click / tool browser.
    for step in range(2):
        rows.append({
            "session_id": "fixture_traj_b",
            "index": step,
            "time": f"2026-12-27T09:20:{step:02d}Z",
            "embedding": vec(),
            "next_observation_vector": vec(),
            "action_name": "click",
            "tool_name": "browser",
            "tool_params": {"target": "button"},
            "error": None,
            "success": True,
            "reward": 0.5,
        })
    # Trajectory E: two transitions, action refine / tool search.
    for step in range(2):
        rows.append({
            "trajectory_id": "fixture_traj_e",
            "step": step,
            "timestamp": f"2026-12-27T09:30:{step:02d}Z",
            "state": vec(),
            "next_state": vec(),
            "action_name": "refine",
            "tool_name": "search",
            "success": True,
            "reward": 0.4,
        })
    # Bad JSON line (recorded, not fatal).
    rows.append("{this is not valid json")
    # Missing next-state vector.
    rows.append({
        "trajectory_id": "fixture_traj_c",
        "step": 0,
        "state_vector": vec(),
        "action": "navigate",
        "tool": "browser",
        "success": False,
        "reward": 0.0,
    })
    # Dimension mismatch.
    rows.append({
        "trajectory_id": "fixture_traj_d",
        "step": 0,
        "state_vector": vec(),
        "next_state_vector": [1.0, 2.0, 3.0],
        "action": "scroll",
        "tool": "browser",
    })
    return rows


# --------------------------------------------------------------------------- #
# Top-level runner
# --------------------------------------------------------------------------- #

def run_p7(config: dict[str, Any]) -> dict[str, Any]:
    source: Any = config.get("source")
    use_fixture = bool(config.get("fixture", False))
    if use_fixture:
        source = _build_fixture()
        data_source = "built_in_fixture"
    elif source is None:
        raise TrajectorySchemaError("either --input or --fixture must be supplied", "NO_INPUT")
    else:
        data_source = "user_provided_file"

    parsed = parse_records(source)
    records = parsed["records"]
    label_records = parsed["label_records"]

    if not records and not label_records:
        raise MissingVectorError(
            "No usable trajectory rows: every row was rejected. Pre-computed state / "
            "observation / embedding vectors are required for transition evaluation; "
            "this package does not call external models or run local embedding inference.")

    label_stats = _label_stats(records + label_records)
    if not records:
        # Label-only dataset: report statistics, no transition evaluation.
        payload: dict[str, Any] = {
            "config": {**config, "data_source": data_source,
                       "teacher_forced": True, "closed_loop": False,
                       "world_model_trained": False},
            "data_summary": _data_summary(parsed, [], {}, None, label_stats),
            "single_step": {},
            "rollout_curve": [],
            "bootstrap_trajectory": None,
            "bootstrap_row_auxiliary": None,
            "label_stats": label_stats,
            "neural": {
                "enabled": False,
                "reason_code": "LABEL_ONLY_NO_VECTOR",
                "reason": NEURAL_SKIP_CODES["LABEL_ONLY_NO_VECTOR"],
                "config": {},
                "metrics": None,
                "per_seed": [],
                "note": "No state/next-state vectors; no mini encoder or world model trained.",
            },
            "boundary_notes": [
                "Dataset contains scalar labels only; no state transition model trained.",
                "closed_loop=false; teacher_forced=true applies to transition rows only.",
            ],
        }
        return payload

    per_seed: list[dict[str, Any]] = []
    neural_entries: list[dict[str, Any]] = []
    split_info: dict[str, Any] = {}
    unseen: dict[str, int] = {"test_unseen_action_count": 0, "test_unseen_tool_count": 0}
    vocab_sizes: dict[str, int] = {}
    neural_flag = bool(config.get("neural_enabled", False))
    ncfg = config.get("neural_config", {})

    for seed in config["seeds"]:
        train, test, split_info = split_records(
            records, config["mode"], config["test_ratio"], seed)
        step_result = _single_step(
            train, test, config["ridge_alpha"], config["knn_k"],
            config["bootstrap"], seed)
        rollout = _rollout(train, test, config["ridge_alpha"], config["horizon"])
        train_actions = [r["action"] for r in train]
        test_actions = [r["action"] for r in test]
        unseen = _unseen_marks(test, train_actions)
        feat_tr = baselines.encode_action_feature(train_actions, train_actions)
        feat_te = baselines.encode_action_feature(test_actions, train_actions)
        vocab_sizes = {
            "action_name": len({a["name"] for a in train_actions}),
            "tool": len({a["tool"] for a in train_actions}),
            "relation_type": len({a["relation_type"] for a in train_actions}),
            "action_feature_dim": int(feat_tr.shape[1]),
        }

        neural_entry: dict[str, Any] = {"seed": seed}
        if not neural_flag:
            neural_entry.update({"metrics": None, "skipped": True,
                                 "reason_code": "NEURAL_DISABLED_BY_FLAG"})
        else:
            skip_code = _neural_skip_code(train, test)
            if skip_code is not None:
                neural_entry.update({"metrics": None, "skipped": True,
                                     "reason_code": skip_code})
            else:
                try:
                    neural_entry["metrics"] = _train_neural_one_seed(
                        train, test, feat_tr, feat_te, seed, ncfg)
                    neural_entry["skipped"] = False
                except Exception as exc:  # structured skip; CLI must not crash
                    neural_entry.update({
                        "metrics": None, "skipped": True,
                        "reason_code": "TRAINING_ERROR",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
        neural_entries.append(neural_entry)

        per_seed.append({
            "seed": seed,
            "single_step": step_result["single_step"],
            "rollout": rollout,
            "bootstrap_trajectory": step_result["bootstrap_trajectory"],
            "bootstrap_row_auxiliary": step_result["bootstrap_row_auxiliary"],
            "n_train": step_result["n_train"],
            "n_test": step_result["n_test"],
            "unseen": unseen,
        })

    aggregate = _aggregate(per_seed)
    curve = _aggregate_curve(per_seed)
    neural_enabled_any = any(e.get("metrics") is not None for e in neural_entries)
    first_code = next((e["reason_code"] for e in neural_entries if e.get("reason_code")), None)
    neural_payload: dict[str, Any] = {
        "enabled": neural_enabled_any,
        "reason_code": None if neural_enabled_any else first_code,
        "reason": NEURAL_SKIP_CODES.get(first_code, ""),
        "config": ncfg,
        "metrics": _aggregate_neural(neural_entries),
        "per_seed": neural_entries,
        "note": ("Mini P5-style encoder/predictor trained on cached offline vectors; "
                 "teacher-forced offline evaluation; not a real Agent world model."),
    }

    payload = {
        "config": {
            "mode": config["mode"],
            "seeds": list(config["seeds"]),
            "test_ratio": config["test_ratio"],
            "ridge_alpha": config["ridge_alpha"],
            "knn_k": config["knn_k"],
            "horizon": config["horizon"],
            "bootstrap": config["bootstrap"],
            "data_source": data_source,
            "teacher_forced": True,
            "closed_loop": False,
            "world_model_trained": True,
            "neural_enabled": neural_flag,
        },
        "data_summary": _data_summary(parsed, per_seed, unseen, vocab_sizes, label_stats,
                                       split_info),
        "single_step": aggregate,
        "rollout_curve": curve,
        "bootstrap_trajectory": per_seed[0]["bootstrap_trajectory"],
        "bootstrap_row_auxiliary": per_seed[0]["bootstrap_row_auxiliary"],
        "label_stats": label_stats,
        "neural": neural_payload,
        "per_seed": per_seed,
        "boundary_notes": [
            "Teacher-forced rollout feeds recorded actions; this is not autonomous "
            "planning or closed-loop control (closed_loop=false).",
            "Action one-hot vocabulary is fitted on training trajectories only; unseen "
            "test categories produce an all-zero block and are counted explicitly.",
            "Built-in fixture rows are synthetic and must not be reported as real Agent "
            "trajectories.",
            "No external model, network call, or local embedding inference occurs.",
        ],
    }
    return payload


def _data_summary(
    parsed: dict[str, Any],
    per_seed: list[dict[str, Any]],
    unseen: dict[str, int],
    vocab_sizes: Optional[dict[str, int]],
    label_stats: dict[str, Any],
    split_info: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    records = parsed["records"]
    traj_ids = sorted({r["trajectory_id"] for r in records})
    unseen = unseen or {}
    summary: dict[str, Any] = {
        "n_trajectories": len(traj_ids),
        "n_vector_rows": len(records),
        "n_label_rows": len(parsed["label_records"]),
        "n_dropped": len(parsed["dropped"]),
        "dropped_by_reason": parsed["dropped_by_reason"],
        "dropped_rows": parsed["dropped"],
        "vector_dim": parsed["vector_dim"],
        "missing_field_counts": parsed["missing_field_counts"],
        "vocab_sizes": vocab_sizes or {},
        "unseen": unseen,
        "label_availability": {
            "n_with_success": label_stats["n_with_success"],
            "n_with_reward": label_stats["n_with_reward"],
        },
    }
    if split_info:
        summary["split_info"] = split_info
    if per_seed:
        summary["n_train_rows"] = per_seed[0]["n_train"]
        summary["n_test_rows"] = per_seed[0]["n_test"]
    return summary


# --------------------------------------------------------------------------- #
# Report writing
# --------------------------------------------------------------------------- #

def _write_reports(out_dir: Path, config_tag: str, payload: dict[str, Any],
                   md_body: str, seed: Optional[int]) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = reporting.timestamp_now()
    base = f"p7_real_trajectory_{config_tag}_{ts}"
    json_path = out_dir / f"{base}.json"
    md_path = out_dir / f"{base}.md"

    data_source = payload["config"]["data_source"]
    synthetic = data_source == "built_in_fixture"
    disclaimer = (
        "【内置夹具实验】本报告使用 atb 包内合成夹具行；不是真实 Agent 轨迹、真实嵌入"
        "或已训练模型。指标仅用于校验离线接入管线与基线行为。"
        if synthetic else
        "【离线用户轨迹接入】报告基于用户提供的离线 JSONL 与预计算向量；未调用外部"
        "模型、未联网、未上传任何数据。评估为 teacher-forced，closed_loop=false。"
    )
    payload["report_meta"] = {
        "stage": "p7_real_trajectory",
        "synthetic": synthetic,
        "data_source": data_source,
        "closed_loop": False,
        "teacher_forced": True,
        "experiment_kind": "real_trajectory_ingestion_fixture" if synthetic
        else "real_trajectory_ingestion",
        "disclaimer": disclaimer,
        "timestamp": ts,
        "seed": seed,
        "package": "atb",
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = [
        disclaimer, "",
        f"- Data source: {data_source}",
        f"- Stage: p7_real_trajectory",
        f"- Config tag: {config_tag}",
        f"- Timestamp: {ts}",
    ]
    if seed is not None:
        meta.append(f"- Seed: {seed}")
    meta += [f"- JSON artifact: `{json_path.name}`", "", "---", ""]
    md_path.write_text("\n".join(meta) + md_body, encoding="utf-8")
    return {"json": json_path, "md": md_path}


def _render_md(payload: dict[str, Any]) -> str:
    summary = payload["data_summary"]
    lines: list[str] = ["## P7 真实轨迹接入层（夹具 / 离线 JSONL）", ""]
    lines.append("### 数据清单")
    lines.append(f"- 轨迹数：{summary['n_trajectories']}；向量行：{summary['n_vector_rows']}；"
                 f"标签行：{summary['n_label_rows']}；丢弃行：{summary['n_dropped']}")
    lines.append(f"- 向量维度：{summary['vector_dim']}")
    if summary.get("vocab_sizes"):
        v = summary["vocab_sizes"]
        lines.append(f"- 动作词表：name {v.get('action_name')} / tool {v.get('tool')} / "
                     f"relation {v.get('relation_type')}（特征宽 {v.get('action_feature_dim')}）")
    u = summary.get("unseen") or {}
    lines.append(f"- 未见类别计数：action {u.get('test_unseen_action_count', 0)}，"
                 f"tool {u.get('test_unseen_tool_count', 0)}（全零块，不编造类别）")
    if summary["dropped_by_reason"]:
        lines.append("- 丢弃原因分布：")
        for reason, count in summary["dropped_by_reason"].items():
            lines.append(f"  - `{reason}`: {count}")
    split_info = summary.get("split_info")
    if split_info:
        lines.append(f"- 切分模式：{split_info['mode']}"
                     f"（轨迹不跨边：{not split_info['trajectories_may_be_split']}）")

    if payload["single_step"]:
        lines += ["", "### 单步基线（mean±std，跨 seeds）", ""]
        lines.append("| 方法 | MSE | cosine | hit@5 |")
        lines.append("|---|---:|---:|---:|")
        for method, vals in payload["single_step"].items():
            lines.append(
                f"| {method} | {reporting.fmt(vals['mse']['mean'])} ± "
                f"{reporting.fmt(vals['mse']['std'])} | "
                f"{reporting.fmt(vals['cosine']['mean'])} ± "
                f"{reporting.fmt(vals['cosine']['std'])} | "
                f"{reporting.fmt(vals['hit_at_5']['mean'])} ± "
                f"{reporting.fmt(vals['hit_at_5']['std'])} |")
        lines += ["", "### Teacher-forced rollout 曲线", ""]
        lines.append("| horizon | MSE | cosine | multi-hop hit@5 | path hit rate |")
        lines.append("|---:|---:|---:|---:|---:|")
        for entry in payload["rollout_curve"]:
            lines.append(
                f"| {entry['horizon']} | {reporting.fmt(entry['mse']['mean'])} | "
                f"{reporting.fmt(entry['cosine']['mean'])} | "
                f"{reporting.fmt(entry['multi_hop_hit_at_5']['mean'])} | "
                f"{reporting.fmt(entry['path_hit_rate']['mean'])} |")
        boot = payload.get("bootstrap_trajectory")
        if boot:
            lines += ["", "### 配对 bootstrap（action_ridge − state_only_ridge，cosine）",
                      f"- 单位：{boot['unit']}；diff={reporting.fmt(boot['diff'])}；"
                      f"95% CI=[{reporting.fmt(boot['ci95_low'])}, "
                      f"{reporting.fmt(boot['ci95_high'])}]"]
    else:
        lines += ["", "### 标签 / 风险统计（无向量，未训练状态模型）"]
    ls = payload.get("label_stats")
    if ls:
        lines += ["", "### 标签统计"]
        lines.append(f"- 标签行：{ls['n_label_rows']}；成功率："
                     f"{reporting.fmt(ls['success_rate'])}；"
                     f"reward mean={reporting.fmt(ls['reward_mean'])} "
                     f"std={reporting.fmt(ls['reward_std'])}")
        lines.append(f"- label_only_world_model_trained="
                     f"{ls['label_only_world_model_trained']}：{ls['note']}")

    neural = payload.get("neural")
    if neural:
        lines += ["", "### 可选神经路径（P5 风格 mini encoder / predictor）"]
        if neural["enabled"] and neural.get("metrics"):
            m = neural["metrics"]
            lines.append("| Metric | mean | std |")
            lines.append("|---|---:|---:|")
            for key in NEURAL_METRIC_KEYS:
                lines.append(
                    f"| {key} | {reporting.fmt(m[key]['mean'])} | "
                    f"{reporting.fmt(m[key]['std'])} |")
        else:
            lines.append(f"- 跳过：`{neural['reason_code']}` — {neural['reason']}")

    lines += ["", "### 边界与说明"]
    for note in payload["boundary_notes"]:
        lines.append(f"- {note}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P7 real Agent trajectory ingestion layer")
    parser.add_argument("--input", type=Path, help="JSONL trajectory file (offline)")
    parser.add_argument("--fixture", action="store_true", help="use built-in synthetic fixture")
    parser.add_argument("--mode", choices=("group", "time"), default="group")
    parser.add_argument("--test-ratio", type=float, default=0.25)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 12, 13))
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--knn-k", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--train-neural-jepa", action="store_true",
                        help="train a small P5-style encoder/predictor on cached vectors")
    parser.add_argument("--neural-steps", type=int, default=150)
    parser.add_argument("--neural-batch", type=int, default=16)
    parser.add_argument("--neural-z-dim", type=int, default=6)
    parser.add_argument("--neural-hidden", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--tag", default=None)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, Path]:
    args = parse_args(argv)
    config: dict[str, Any] = {
        "source": str(args.input) if args.input is not None else None,
        "fixture": args.fixture,
        "mode": args.mode,
        "test_ratio": args.test_ratio,
        "seeds": list(args.seeds),
        "ridge_alpha": args.ridge_alpha,
        "knn_k": args.knn_k,
        "horizon": args.horizon,
        "bootstrap": args.bootstrap,
        "neural_enabled": args.train_neural_jepa,
        "neural_config": {
            "z_dim": args.neural_z_dim,
            "hidden": args.neural_hidden,
            "steps": args.neural_steps,
            "batch": args.neural_batch,
            "lr": 1e-3,
            "ema_tau": 0.99,
            "grad_clip": 1.0,
        },
    }
    payload = run_p7(config)
    base_tag = f"{args.mode}_fixture" if args.fixture else f"{args.mode}_input"
    if args.train_neural_jepa:
        base_tag += "_neural"
    tag = args.tag or base_tag
    md_body = _render_md(payload)
    return _write_reports(args.out_dir, tag, payload, md_body, seed=args.seeds[0])


if __name__ == "__main__":
    main()
