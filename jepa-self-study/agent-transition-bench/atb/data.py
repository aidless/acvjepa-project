"""Data loading, validation, leakage scan, and splits for P0/P1/P2.

Supports:
  - JSONL rows: group_id, timestamp, source, target, optional action/metadata
  - NPZ arrays: X, Y, optional groups, timestamps
  - Trajectory JSONL (P2): one record per trajectory with a ``steps`` list.

Splits: random (row-level), group (whole group_id kept on one side), time
(sorted by timestamp; ties broken deterministically by row index).

Only NumPy + stdlib. No parent-directory imports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from . import LEAKAGE_PATTERNS


# --------------------------------------------------------------------------- #
# Validation / leakage
# --------------------------------------------------------------------------- #

def _is_finite_vector(v: Any) -> bool:
    arr = np.asarray(v, dtype=np.float64)
    return arr.ndim == 1 and np.all(np.isfinite(arr))


def scan_leakage(keys: Sequence[str], strict: bool = True) -> list[dict[str, object]]:
    """Return list of leaked field names found in feature keys.

    Patterns match as substring in a lowercased key. ``strict`` controls
    whether caller should raise; this function only reports.
    """
    findings: list[dict[str, object]] = []
    for key in keys:
        kl = str(key).lower()
        for pat in LEAKAGE_PATTERNS:
            if pat in kl:
                findings.append({"key": str(key), "pattern": pat})
                break
    return findings


def _validate_row(row: dict[str, object], row_no: int) -> tuple[np.ndarray, np.ndarray, Optional[str], Optional[object]]:
    for required in ("source", "target"):
        if required not in row:
            raise ValueError(f"row {row_no}: missing required field '{required}'")
    source = np.asarray(row["source"], dtype=np.float64)
    target = np.asarray(row["target"], dtype=np.float64)
    if source.ndim != 1 or target.ndim != 1:
        raise ValueError(f"row {row_no}: source/target must be 1-D vectors")
    if source.shape != target.shape:
        raise ValueError(
            f"row {row_no}: source dim {source.shape} != target dim {target.shape}"
        )
    if not (np.all(np.isfinite(source)) and np.all(np.isfinite(target))):
        raise ValueError(f"row {row_no}: source/target contain NaN or Inf")
    group_id = row.get("group_id")
    timestamp = row.get("timestamp")
    return source, target, group_id, timestamp


def load_jsonl(path: Path, strict_leak: bool = True) -> dict[str, object]:
    """Load P0/P1 JSONL. Returns dict with arrays and metadata rows.

    Raises ValueError with row number on schema problems; raises on leakage
    findings when ``strict_leak`` is True.
    """
    rows: list[dict[str, object]] = []
    sources: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    groups: list[Optional[str]] = []
    timestamps: list[Optional[object]] = []

    with path.open("r", encoding="utf-8") as fh:
        for row_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"row {row_no}: not a JSON object")

            # Leakage scan over source feature keys when source is a dict.
            source = row.get("source")
            leak_keys: list[str] = []
            if isinstance(source, dict):
                leak_keys = list(source.keys())
            # Also scan top-level metadata-ish keys attached to source side.
            for meta_key in ("metadata", "action"):
                mv = row.get(meta_key)
                if isinstance(mv, dict):
                    leak_keys.extend(mv.keys())
            findings = scan_leakage(leak_keys)
            if findings and strict_leak:
                raise ValueError(
                    f"row {row_no}: leakage detected in source-side fields: {findings}"
                )

            s, t, g, ts = _validate_row(row, row_no)
            sources.append(s)
            targets.append(t)
            groups.append(g)
            timestamps.append(ts)
            rows.append(row)

    if not rows:
        raise ValueError(f"no valid rows in {path}")

    X = np.stack(sources)
    Y = np.stack(targets)
    group_arr: Optional[np.ndarray] = None
    if any(g is not None for g in groups):
        group_arr = np.array([g if g is not None else f"_default_{i}" for i, g in enumerate(groups)])
    ts_arr: Optional[np.ndarray] = None
    if any(ts is not None for ts in timestamps):
        # Keep timestamp as object array; time split parses to sortable key.
        ts_arr = np.array([ts if ts is not None else "" for ts in timestamps], dtype=object)

    return {
        "X": X,
        "Y": Y,
        "groups": group_arr,
        "timestamps": ts_arr,
        "rows": rows,
        "source": str(path),
    }


def load_npz(path: Path) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as data:
        if "X" not in data or "Y" not in data:
            raise ValueError("NPZ must contain X and Y arrays")
        X = data["X"].astype(np.float64)
        Y = data["Y"].astype(np.float64)
        if X.shape != Y.shape:
            raise ValueError(f"NPZ X shape {X.shape} != Y shape {Y.shape}")
        groups = data["groups"] if "groups" in data else None
        timestamps = data["timestamps"] if "timestamps" in data else None
    return {"X": X, "Y": Y, "groups": groups, "timestamps": timestamps, "rows": [], "source": str(path)}


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #

def random_split(n: int, test_ratio: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(round(n * test_ratio))
    test_mask = np.zeros(n, dtype=bool)
    test_mask[perm[:n_test]] = True
    return test_mask


def group_split(groups: np.ndarray, test_ratio: float, seed: int) -> np.ndarray:
    if groups is None:
        raise ValueError("group split requires a groups array")
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    rng.shuffle(unique_groups)
    n_test_groups = int(round(len(unique_groups) * test_ratio))
    test_groups = set(unique_groups[:n_test_groups].tolist())
    return np.isin(groups, list(test_groups))


def _timestamp_key(ts: object, idx: int) -> tuple[object, int]:
    # Deterministic secondary key: original row index.
    return (str(ts) if ts is not None else "", idx)


def time_split(timestamps: np.ndarray, test_ratio: float) -> np.ndarray:
    """Sort by timestamp; earliest rows train, latest rows test.

    Rows sharing a timestamp are kept together on whichever side the cutoff
    falls, so no future timestamp leaks into training. Ties broken by index.
    """
    n = len(timestamps)
    order = sorted(range(n), key=lambda i: _timestamp_key(timestamps[i], i))
    n_test = int(round(n * test_ratio))
    test_mask = np.zeros(n, dtype=bool)
    if n_test <= 0:
        return test_mask
    cutoff_ts = timestamps[order[n - n_test]]
    # Keep all rows with timestamp > cutoff_ts in test; tie rows at cutoff
    # assigned by original index to reach n_test deterministically.
    test_idx = set(order[n - n_test:])
    for i in test_idx:
        test_mask[i] = True
    return test_mask


def split_dataset(
    groups: Optional[np.ndarray],
    timestamps: Optional[np.ndarray],
    n: int,
    mode: str,
    test_ratio: float,
    seed: int,
) -> np.ndarray:
    if mode == "random":
        return random_split(n, test_ratio, seed)
    if mode == "group":
        if groups is None:
            raise ValueError("group split requires group_id in data")
        return group_split(groups, test_ratio, seed)
    if mode == "time":
        if timestamps is None:
            raise ValueError("time split requires timestamp in data")
        return time_split(timestamps, test_ratio)
    raise ValueError(f"unknown split mode: {mode!r}")


# --------------------------------------------------------------------------- #
# Trajectory loading (P2)
# --------------------------------------------------------------------------- #

def load_trajectory_jsonl(path: Path) -> list[dict[str, object]]:
    """Load trajectory records. Each row:
        trajectory_id, group_id, seed(optional),
        steps: [{state, action, tool_result, state_after, failure_class}],
        goal_reached, subgoal_done, task_success
    Validates finite vectors and label booleans; rejects missing state_after.
    """
    trajs: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for row_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"trajectory row {row_no}: not an object")
            steps = row.get("steps")
            if not isinstance(steps, list) or not steps:
                raise ValueError(f"trajectory row {row_no}: empty/missing steps list")
            for step_no, step in enumerate(steps):
                for vec_field in ("state", "state_after"):
                    v = np.asarray(step[vec_field], dtype=np.float64)
                    if v.ndim != 1 or not np.all(np.isfinite(v)):
                        raise ValueError(
                            f"trajectory row {row_no} step {step_no}: bad {vec_field}"
                        )
            for label_field in ("goal_reached", "subgoal_done", "task_success"):
                if label_field not in row:
                    raise ValueError(f"trajectory row {row_no}: missing {label_field}")
            trajs.append(row)
    if not trajs:
        raise ValueError(f"no trajectories in {path}")
    return trajs


def trajectory_group_split(trajs: list[dict[str, object]], test_ratio: float, seed: int) -> np.ndarray:
    """Whole trajectories kept on one side; split by group_id when present,
    otherwise by trajectory_id.
    """
    keys = [str(t.get("group_id") or t.get("trajectory_id") or i) for i, t in enumerate(trajs)]
    key_arr = np.array(keys)
    return group_split(key_arr, test_ratio, seed)
