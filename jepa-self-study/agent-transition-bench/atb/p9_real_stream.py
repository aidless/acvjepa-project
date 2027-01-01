"""P9 real-stream gate: schema, loader, and offline TTT / OOD evaluation.

This module defines the deployable counterpart to P9's synthetic protocol. It
consumes JSONL step records with four explicit roles:

* ``source_train`` – source transitions used to fit the frozen Ridge predictor;
* ``source_cal`` – held-out source transitions used to calibrate the p95
  residual threshold (must not share trajectories with ``source_train``);
* ``target_stream`` – time-ordered target transitions used for prequential
  online TTT (predict first, then observe and update);
* ``target_eval`` – held-out target trajectories used to test whether the
  adapted predictor persists on fresh target data.

Calibration: by default the OOD threshold is the p95 of the full-source
model's residuals on ``source_cal`` (``calibration="pooled"``). With
``calibration="loeo"`` the reference residuals are leave-one-environment-out:
for each source environment, a separate Ridge model is fit on all
``source_train`` and ``source_cal`` rows from the *other* environments and
scored on that environment's ``source_cal`` rows. That is the real-stream
counterpart of P9c's leave-one-env-out calibration (a more conservative
threshold for an unseen environment). LOEO needs at least two source
environments and a non-empty training pool after each exclusion, otherwise
the gate is BLOCKED. AUROC is always computed from the pooled full-source
``source_cal`` residuals vs target residuals so it is invariant to the
calibration reference.

Rows must carry a pre-computed ``state`` and ``next_state`` vector, an action,
a trajectory/session id, a step index, an environment id, and a role label.
No embedding model is called; no raw text is embedded here.

The gate returns P8-style checks with statuses PASS / WARN / FAIL / BLOCK /
INCONCLUSIVE and exit codes PASS=0, WARN=0, FAIL=1, BLOCKED=2. Thresholds are
teaching / CI placeholders and must be calibrated on real data. The built-in
fixture is synthetic and never counts as real evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from . import metrics
from . import p9_ttt_shift as p9
from . import reporting

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"
BLOCK = "BLOCK"
SKIP = "SKIP"
INCONCLUSIVE = "INCONCLUSIVE"

SEVERITY_BLOCK = "BLOCK"
SEVERITY_WARN = "WARN"
SEVERITY_GATE = "GATE"

ROLES = ("source_train", "source_cal", "target_stream", "target_eval")

STREAM_KEYS = ("stream", "role", "split")
TRAJ_KEYS = ("trajectory_id", "session_id", "traj_id", "group_id")
STEP_KEYS = ("step", "index", "t", "step_index")
ENV_KEYS = ("environment_id", "env_id", "environment")
TIMESTAMP_KEYS = ("timestamp", "time", "ts")
STATE_KEYS = ("state", "state_vector", "observation", "observation_vector", "embedding")
NEXT_KEYS = ("next_state", "next_state_vector", "next_observation", "next_state_after",
             "state_after", "target")
ACTION_KEYS = ("action", "action_name")
ACTION_NAME_KEYS = ("name", "action_name")
TOOL_KEYS = ("tool", "tool_name")

ROLE_ALIASES = {
    "source_train": "source_train",
    "source-train": "source_train",
    "source_cal": "source_cal",
    "source_calibration": "source_cal",
    "calibration": "source_cal",
    "source_eval": "source_cal",
    "target_stream": "target_stream",
    "stream": "target_stream",
    "target": "target_stream",
    "target_eval": "target_eval",
    "target_evaluation": "target_eval",
    "target_holdout": "target_eval",
}

DEFAULT_CONFIG: dict[str, Any] = {
    "warmup": 20,
    "ridge_alpha": 1.0,
    "bootstrap": 500,
    "seed": 0,
    "min_rows_source_train": 20,
    "min_rows_source_cal": 10,
    "min_rows_target_stream": 20,
    "min_rows_target_eval": 10,
    "min_trajectories_source_train": 1,
    "min_trajectories_source_cal": 1,
    "min_trajectories_target_stream": 2,
    "min_trajectories_target_eval": 2,
    "max_unseen_action_ratio": 0.10,
    "min_ood_auroc": 0.70,
    "min_target_flag_rate": 0.50,
    "calibration": "pooled",
}

THRESHOLD_NOTE = (
    "默认 min_rows / min_trajectories / min_ood_auroc / min_target_flag_rate "
    "均为教学或 CI 占位阈值，需按真实数据与任务校准；"
    "通过合成 fixture 只证明管线可运行，不构成真实环境证据。"
)


class StreamSchemaError(Exception):
    """Schema-level problem with a stable error code."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

def _pick(row: dict[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _as_vector(raw: Any) -> Optional[np.ndarray]:
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    return arr


def _as_step(raw: Any) -> Optional[int]:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    if val < 0:
        return None
    return val


def _action_key(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        return text or None
    if isinstance(raw, dict):
        name = _pick(raw, ACTION_NAME_KEYS)
        if name is None:
            return None
        name_s = str(name).strip()
        if not name_s:
            return None
        tool = _pick(raw, TOOL_KEYS)
        if tool is not None and str(tool).strip():
            return f"{name_s}::{str(tool).strip()}"
        return name_s
    return None


def parse_stream(source: Any) -> dict[str, Any]:
    """Parse JSONL text, a path, or a list of row dicts.

    Returns ``records`` (validated rows), ``dropped`` (line_no / reason), and
    vector dimension summary. A bad line is dropped with a reason; parsing
    never crashes on one malformed row.
    """
    lines: list[Any]
    if isinstance(source, Path):
        lines = source.read_text(encoding="utf-8").splitlines()
    elif isinstance(source, str):
        if "\n" not in source and source.strip() and Path(source).exists():
            lines = Path(source).read_text(encoding="utf-8").splitlines()
        else:
            lines = source.splitlines()
    elif isinstance(source, list):
        lines = source
    else:
        raise StreamSchemaError("source must be JSONL text, a path, or a list", "BAD_SOURCE")

    records: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    def _drop(line_no: int, reason: str, detail: str) -> None:
        dropped.append({"line_no": line_no, "reason": reason, "detail": detail})

    for line_no, item in enumerate(lines, start=1):
        if isinstance(item, dict):
            row = item
        elif isinstance(item, str):
            if not item.strip():
                continue
            try:
                row = json.loads(item)
            except json.JSONDecodeError as exc:
                _drop(line_no, "invalid_json", str(exc))
                continue
        else:
            _drop(line_no, "invalid_row_type", type(item).__name__)
            continue
        if not isinstance(row, dict):
            _drop(line_no, "invalid_row_type", type(row).__name__)
            continue

        raw_role = _pick(row, STREAM_KEYS)
        role = ROLE_ALIASES.get(str(raw_role).strip().lower()) if raw_role is not None else None
        if role is None:
            _drop(line_no, "invalid_role", repr(raw_role))
            continue

        traj = _pick(row, TRAJ_KEYS)
        if traj is None or not str(traj).strip():
            _drop(line_no, "missing_trajectory_id", "")
            continue
        env = _pick(row, ENV_KEYS)
        if env is None or not str(env).strip():
            _drop(line_no, "missing_environment_id", "")
            continue
        step = _as_step(_pick(row, STEP_KEYS))
        if step is None:
            _drop(line_no, "invalid_step", repr(_pick(row, STEP_KEYS)))
            continue
        action = _action_key(_pick(row, ACTION_KEYS))
        if action is None:
            _drop(line_no, "missing_action", repr(_pick(row, ACTION_KEYS)))
            continue
        state = _as_vector(_pick(row, STATE_KEYS))
        next_state = _as_vector(_pick(row, NEXT_KEYS))
        if state is None or next_state is None:
            _drop(line_no, "missing_or_invalid_vector", "")
            continue
        if state.shape[0] != next_state.shape[0]:
            _drop(line_no, "dimension_mismatch",
                  f"state={state.shape[0]} next_state={next_state.shape[0]}")
            continue
        records.append({
            "role": role,
            "trajectory_id": str(traj),
            "environment_id": str(env),
            "step": step,
            "action": action,
            "state": state,
            "next_state": next_state,
            "timestamp": _pick(row, TIMESTAMP_KEYS),
            "line_no": line_no,
        })

    dims = sorted({int(r["state"].shape[0]) for r in records})
    role_counts = {role: 0 for role in ROLES}
    for rec in records:
        role_counts[rec["role"]] += 1
    return {
        "records": records,
        "dropped": dropped,
        "vector_dims": dims,
        "n_records": len(records),
        "n_dropped": len(dropped),
        "role_counts": role_counts,
    }


# --------------------------------------------------------------------------- #
# Checks and evaluation helpers
# --------------------------------------------------------------------------- #

def _make_check(check_id: str, name: str, status: str, severity: str,
                measured: Any, threshold: Any, evidence: str,
                remediation: str) -> dict[str, Any]:
    return {
        "id": check_id,
        "name": name,
        "status": status,
        "severity": severity,
        "measured": measured,
        "threshold": threshold,
        "evidence": evidence,
        "remediation": remediation,
    }


def _merge_config(user_config: Optional[dict[str, Any]]) -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if user_config:
        for key, value in user_config.items():
            if key in cfg:
                cfg[key] = value
    return cfg


def _rows_by_role(records: Sequence[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    return [r for r in records if r["role"] == role]


def _flatten(rows: Sequence[dict[str, Any]]
             ) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Group by trajectory (first appearance), sort steps inside each group."""
    order: list[str] = []
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in rows:
        tid = rec["trajectory_id"]
        if tid not in groups:
            groups[tid] = []
            order.append(tid)
        groups[tid].append(rec)
    out: list[dict[str, Any]] = []
    gids: list[int] = []
    for gi, tid in enumerate(order):
        group = sorted(groups[tid], key=lambda r: r["step"])
        out.extend(group)
        gids.extend([gi] * len(group))
    return out, np.asarray(gids, dtype=np.int64)


def _vocab_and_unseen(records: Sequence[dict[str, Any]]) -> tuple[list[str], dict[str, Any]]:
    train_rows = _rows_by_role(records, "source_train")
    vocab = sorted({r["action"] for r in train_rows})
    vocab_set = set(vocab)
    stats: dict[str, Any] = {}
    for role in ROLES:
        rows = _rows_by_role(records, role)
        n = len(rows)
        unseen = sum(1 for r in rows if r["action"] not in vocab_set)
        stats[role] = {
            "rows": n,
            "unseen_action_rows": unseen,
            "unseen_action_ratio": float(unseen / n) if n else float("nan"),
        }
    return vocab, stats


def _features(rows: Sequence[dict[str, Any]], vocab: dict[str, int], dim: int
              ) -> np.ndarray:
    n = len(rows)
    if n == 0:
        return np.zeros((0, dim + len(vocab) + 1), dtype=np.float64)
    states = np.stack([r["state"] for r in rows]).astype(np.float64)
    onehot = np.zeros((n, len(vocab)), dtype=np.float64)
    for i, rec in enumerate(rows):
        idx = vocab.get(rec["action"])
        if idx is not None:
            onehot[i, idx] = 1.0
    return np.concatenate(
        [states, onehot, np.ones((n, 1), dtype=np.float64)], axis=1
    )


def _row_mse(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.mean((pred - target) ** 2, axis=1)


def _loeo_cal_residuals(
    flat_train: Sequence[dict[str, Any]],
    flat_cal: Sequence[dict[str, Any]],
    vocab: dict[str, int],
    dim: int,
    alpha: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Leave-one-environment-out reference residuals for ``source_cal``.

    For each environment present in ``source_cal``, fit a Ridge model on all
    ``source_train`` rows plus ``source_cal`` rows from the *other*
    environments, then score this environment's ``source_cal`` rows.
    """
    envs = sorted({str(r["environment_id"]) for r in flat_cal})
    feature_dim = dim + len(vocab) + 1
    all_res = []
    per_env: dict[str, Any] = {}
    for env in envs:
        train_rows = [r for r in flat_train if str(r["environment_id"]) != env]
        train_rows += [r for r in flat_cal if str(r["environment_id"]) != env]
        test_rows = [r for r in flat_cal if str(r["environment_id"]) == env]
        acc = p9.RidgeAccumulator(feature_dim)
        acc.add(
            _features(train_rows, vocab, dim),
            np.stack([r["next_state"] for r in train_rows]),
        )
        theta = acc.theta(alpha)
        res = _row_mse(
            _features(test_rows, vocab, dim) @ theta,
            np.stack([r["next_state"] for r in test_rows]),
        )
        all_res.append(res)
        per_env[env] = {
            "n_rows": len(res),
            "mean_residual": float(np.mean(res)),
            "train_rows": len(train_rows),
        }
    return np.concatenate(all_res), per_env


def _summarize(checks: Sequence[dict[str, Any]]) -> tuple[str, int]:
    statuses = [c["status"] for c in checks]
    if BLOCK in statuses:
        return "BLOCKED", 2
    if FAIL in statuses:
        return "FAIL", 1
    if WARN in statuses or INCONCLUSIVE in statuses:
        return "WARN", 0
    return "PASS", 0


# --------------------------------------------------------------------------- #
# Main gate
# --------------------------------------------------------------------------- #

def evaluate_gate(
    parsed: dict[str, Any],
    user_config: Optional[dict[str, Any]] = None,
    data_source: str = "user_provided_file",
    synthetic: bool = False,
) -> dict[str, Any]:
    cfg = _merge_config(user_config)
    records = parsed["records"]
    checks: list[dict[str, Any]] = []

    role_counts = {role: len(_rows_by_role(records, role)) for role in ROLES}
    missing_roles = [role for role in ROLES if role_counts[role] == 0]
    checks.append(_make_check(
        "data.roles", "四类角色齐全（source_train / source_cal / target_stream / target_eval）",
        BLOCK if missing_roles else PASS, SEVERITY_BLOCK,
        {"role_counts": role_counts, "missing_roles": missing_roles},
        "每类角色至少 1 条有效记录",
        f"缺少角色：{missing_roles}。" if missing_roles else "四类角色均有有效记录。",
        "按 schema 补齐缺失角色后重跑。" if missing_roles else "—",
    ))

    n_dropped = int(parsed.get("n_dropped", 0))
    dropped = list(parsed.get("dropped", []))
    checks.append(_make_check(
        "data.invalid_rows", "无效行显式记录（不静默丢弃）",
        WARN if n_dropped else PASS, SEVERITY_WARN,
        {"n_dropped": n_dropped, "samples": dropped[:5], "reasons": _reason_counts(dropped)},
        "0 条无效行",
        f"解析时丢弃 {n_dropped} 行（见 measured.samples / reasons）。" if n_dropped
        else "没有无效行。",
        "修复或补齐被丢弃行的 role / id / step / action / 向量 / 环境 id。" if n_dropped else "—",
    ))

    dims = parsed.get("vector_dims") or sorted(
        {int(r["state"].shape[0]) for r in records}
    )
    dim_ok = len(dims) == 1
    checks.append(_make_check(
        "data.dimension_consistent", "向量维度一致（且 state 与 next_state 同维）",
        BLOCK if not dim_ok else PASS, SEVERITY_BLOCK,
        {"vector_dims": dims}, "恰好 1 个向量维度",
        f"检测到维度 {dims}。" if dims else "没有可用的向量记录。",
        "统一预计算向量维度（或按维度拆成独立流）后再评估。" if not dim_ok else "—",
    ))

    # Duplicate (role, trajectory, step)
    seen: set[tuple[str, str, int]] = set()
    dups: list[dict[str, Any]] = []
    for rec in records:
        key = (rec["role"], rec["trajectory_id"], rec["step"])
        if key in seen:
            dups.append({"role": key[0], "trajectory_id": key[1], "step": key[2]})
        seen.add(key)
    checks.append(_make_check(
        "data.duplicate_step_keys", "同一角色内 (trajectory_id, step) 不重复",
        BLOCK if dups else PASS, SEVERITY_BLOCK,
        {"n_duplicates": len(dups), "samples": dups[:5]}, "0 个重复键",
        f"发现 {len(dups)} 个重复 (trajectory_id, step)。" if dups else "无重复步骤键。",
        "去重或修正重复的步骤记录后再评估。" if dups else "—",
    ))

    # Step order in input file (per role, trajectory)
    unordered: list[dict[str, Any]] = []
    for role in ROLES:
        per_traj: dict[str, list[int]] = {}
        for rec in _rows_by_role(records, role):
            per_traj.setdefault(rec["trajectory_id"], []).append(rec["step"])
        for tid, steps in per_traj.items():
            if any(steps[i] >= steps[i + 1] for i in range(len(steps) - 1)):
                unordered.append({"role": role, "trajectory_id": tid, "steps": steps[:8]})
    checks.append(_make_check(
        "data.step_order", "轨迹内输入步骤递增（评估前按 step 排序）",
        WARN if unordered else PASS, SEVERITY_WARN,
        {"n_unordered_trajectories": len(unordered), "samples": unordered[:5]},
        "每条轨迹输入顺序严格递增",
        f"{len(unordered)} 条轨迹的输入步序非递增；评估时会按 step 排序。" if unordered
        else "所有轨迹步序递增。",
        "确认 step 时间顺序无误，或修正导出顺序后重跑。" if unordered else "—",
    ))

    # Leakage: trajectory overlap between important splits and env overlap source/target
    traj_sets = {role: {r["trajectory_id"] for r in _rows_by_role(records, role)} for role in ROLES}
    env_sets = {role: {r["environment_id"] for r in _rows_by_role(records, role)} for role in ROLES}
    overlap_checks = {
        "source_train__source_cal": sorted(traj_sets["source_train"] & traj_sets["source_cal"]),
        "target_stream__target_eval": sorted(traj_sets["target_stream"] & traj_sets["target_eval"]),
        "source__target": sorted(
            (traj_sets["source_train"] | traj_sets["source_cal"]) &
            (traj_sets["target_stream"] | traj_sets["target_eval"])
        ),
    }
    env_overlap = sorted(
        (env_sets["source_train"] | env_sets["source_cal"]) &
        (env_sets["target_stream"] | env_sets["target_eval"])
    )
    leak = any(overlap_checks.values()) or bool(env_overlap)
    samples = {k: v[:5] for k, v in overlap_checks.items() if v}
    if env_overlap:
        samples["environment_source__target"] = env_overlap[:5]
    checks.append(_make_check(
        "data.split_leakage", "源/目标与训练/校准/评估轨迹不重叠，源/目标环境 id 不重叠",
        BLOCK if leak else PASS, SEVERITY_BLOCK,
        {"trajectory_overlap": samples, "environment_overlap": env_overlap[:5]},
        "所有交集为空",
        f"发现重叠：{samples}。" if leak else "无轨迹或环境重叠。",
        "重新按 trajectory / environment 切分，确保 train/cal/stream/eval 互斥。"
        if leak else "—",
    ))

    # Sample sizes
    traj_counts = {role: len(traj_sets[role]) for role in ROLES}
    size_failures = []
    for role in ROLES:
        min_rows = cfg.get(f"min_rows_{role}", 0)
        if role_counts[role] < min_rows:
            size_failures.append({"role": role, "kind": "rows",
                                   "actual": role_counts[role], "minimum": min_rows})
        min_traj = cfg.get(f"min_trajectories_{role}", 0)
        if traj_counts[role] < min_traj:
            size_failures.append({"role": role, "kind": "trajectories",
                                   "actual": traj_counts[role], "minimum": min_traj})
    checks.append(_make_check(
        "data.sample_size", "各角色行数与轨迹数达到最低要求",
        INCONCLUSIVE if size_failures else PASS, SEVERITY_WARN,
        {"role_rows": role_counts, "role_trajectories": traj_counts,
         "failures": size_failures},
        {f"min_rows_{r}": cfg[f"min_rows_{r}"] for r in ROLES} |
        {f"min_trajectories_{r}": cfg[f"min_trajectories_{r}"] for r in ROLES},
        f"不足项：{size_failures}。" if size_failures else "各角色样本量达标。",
        "补充真实轨迹/行数，或经用户确认后调整占位阈值并重跑。"
        if size_failures else "—",
    ))

    # Action vocabulary and unseen ratio
    vocab_list, vocab_stats = _vocab_and_unseen(records)
    vocab = {a: i for i, a in enumerate(vocab_list)}
    over_unseen = {
        role: stats for role, stats in vocab_stats.items()
        if stats["rows"] and stats["unseen_action_ratio"] > float(cfg["max_unseen_action_ratio"])
    }
    checks.append(_make_check(
        "data.unseen_actions", "动作词表仅来自 source_train；未见动作比例受限",
        WARN if over_unseen else PASS, SEVERITY_WARN,
        {"vocabulary_size": len(vocab_list), "by_role": vocab_stats,
         "over_threshold": over_unseen},
        f"每类角色 unseen_action_ratio <= {cfg['max_unseen_action_ratio']}",
        f"超过阈值的角色：{list(over_unseen)}。" if over_unseen
        else "各角色未见动作比例均未超阈值。",
        "补充 source_train 中的动作覆盖；未见动作当前编码为全零 one-hot。"
        if over_unseen else "—",
    ))

    # Calibration mode eligibility (pooled vs leave-one-environment-out)
    cal_mode = str(cfg.get("calibration", "pooled")).strip().lower()
    sr_rows = _rows_by_role(records, "source_train")
    sc_rows = _rows_by_role(records, "source_cal")
    cal_envs = sorted({str(r["environment_id"]) for r in sc_rows})
    eligible_loeo = len(cal_envs) >= 2 and all(
        any(str(r["environment_id"]) != e for r in sr_rows) or
        any(str(r["environment_id"]) != e for r in sc_rows)
        for e in cal_envs
    )
    if cal_mode not in ("pooled", "loeo"):
        cal_status = BLOCK
        cal_evidence = f"未知 calibration={cal_mode!r}；只接受 pooled 或 loeo。"
    elif cal_mode == "loeo" and not eligible_loeo:
        cal_status = BLOCK
        cal_evidence = (
            "LOEO 需要 source_cal 至少覆盖 2 个源环境，且逐环境排除后训练池非空；"
            f"当前 source_cal 环境={cal_envs}。"
        )
    else:
        cal_status = PASS
        cal_evidence = f"calibration={cal_mode}；source_cal 环境={cal_envs}。"
    checks.append(_make_check(
        "data.calibration", "校准模式可用（pooled / 至少 2 个源环境的 LOEO）",
        cal_status, SEVERITY_BLOCK,
        {"calibration": cal_mode, "source_cal_environments": cal_envs,
         "loeo_eligible": eligible_loeo},
        "calibration ∈ {pooled, loeo}；LOEO 时 source_cal 环境数 >= 2",
        cal_evidence,
        "改用 calibration=pooled（默认），或补充覆盖 >=2 个源环境的 source_cal。"
        if cal_status != PASS else "—",
    ))

    blocked = any(c["status"] == BLOCK for c in checks)
    evaluation: dict[str, Any] = {}
    metrics_out: dict[str, Any] = {"action_space_size": len(vocab_list)}

    if blocked:
        for cid, name in (
            ("eval.ttt_improvement", "target_stream 上 TTT 是否降低误差"),
            ("eval.ood_separation", "OOD 残差门禁是否分开源校准流与目标流"),
            ("eval.target_eval_adaptation", "适应后模型在 target_eval 上是否保持优势"),
        ):
            checks.append(_make_check(
                cid, name, SKIP, SEVERITY_GATE, {"blocked": True}, "—",
                "存在数据/切分阻断项，未执行评估。", "先修复阻断项后再评估。",
            ))
        overall, code = _summarize(checks)
        return _assemble(parsed, cfg, checks, metrics_out, overall, code,
                         data_source, synthetic, vocab_list, vocab_stats)

    rows = {role: _rows_by_role(records, role) for role in ROLES}
    flat_stream, groups_stream = _flatten(rows["target_stream"])
    flat_eval, groups_eval = _flatten(rows["target_eval"])
    flat_cal, _ = _flatten(rows["source_cal"])
    flat_train, _ = _flatten(rows["source_train"])
    dim = int(dims[0]) if dims else 0

    # Source fit
    Xtr = _features(flat_train, vocab, dim)
    Ytr = np.stack([r["next_state"] for r in flat_train])
    Xcal = _features(flat_cal, vocab, dim)
    Ycal = np.stack([r["next_state"] for r in flat_cal])
    feature_dim = dim + len(vocab) + 1
    src_acc = p9.RidgeAccumulator(feature_dim)
    src_acc.add(Xtr, Ytr)
    theta_src = src_acc.theta(float(cfg["ridge_alpha"]))

    cal_residuals = _row_mse(Xcal @ theta_src, Ycal)
    pooled_threshold = float(np.percentile(cal_residuals, 95))
    if cal_mode == "loeo":
        loeo_residuals, loeo_per_env = _loeo_cal_residuals(
            flat_train, flat_cal, vocab, dim, float(cfg["ridge_alpha"]),
        )
        threshold = float(np.percentile(loeo_residuals, 95))
        threshold_source = "leave_one_env_out"
    else:
        loeo_residuals = None
        loeo_per_env = None
        threshold = pooled_threshold
        threshold_source = "pooled_source_cal"
    metrics_out["source_cal_residual"] = {
        "n": len(cal_residuals),
        "mean": float(np.mean(cal_residuals)),
        "threshold_p95": pooled_threshold,
        "threshold_used": threshold,
        "calibration": cal_mode,
    }

    # Target stream: frozen vs prequential TTT
    Xst = _features(flat_stream, vocab, dim)
    Yst = np.stack([r["next_state"] for r in flat_stream])
    frozen_pred = Xst @ theta_src
    frozen_err = _row_mse(frozen_pred, Yst)

    ttt_acc = p9.RidgeAccumulator(feature_dim)
    ttt_acc.copy_from(src_acc)
    ttt_pred = np.empty_like(Yst)
    ttt_err = np.empty(len(Xst), dtype=np.float64)
    for i in range(len(Xst)):
        p = Xst[i] @ ttt_acc.theta(float(cfg["ridge_alpha"]))
        ttt_pred[i] = p
        ttt_err[i] = float(np.mean((p - Yst[i]) ** 2))
        ttt_acc.add(Xst[i : i + 1], Yst[i : i + 1])
    theta_ttt = ttt_acc.theta(float(cfg["ridge_alpha"]))

    # OOD: source_cal residuals vs target_stream frozen residuals
    source_res = cal_residuals
    target_res = frozen_err
    scores = np.concatenate([source_res, target_res])
    labels = np.concatenate([
        np.zeros(len(source_res), dtype=np.int64),
        np.ones(len(target_res), dtype=np.int64),
    ])
    auroc = metrics.auc_roc(scores, labels)
    source_flag = float(np.mean(source_res > threshold)) if len(source_res) else float("nan")
    target_flag = float(np.mean(target_res > threshold)) if len(target_res) else float("nan")
    ood = {
        "auroc": float(auroc),
        "threshold_p95_source": threshold,
        "threshold_source": threshold_source,
        "pooled_threshold_p95": pooled_threshold,
        "source_flag_rate": source_flag,
        "target_flag_rate": target_flag,
        "source_residual_mean": float(np.mean(source_res)) if len(source_res) else float("nan"),
        "target_residual_mean": float(np.mean(target_res)) if len(target_res) else float("nan"),
    }
    if cal_mode == "loeo" and loeo_residuals is not None:
        ood["loeo"] = {
            "n_residuals": int(len(loeo_residuals)),
            "residual_mean": float(np.mean(loeo_residuals)),
            "per_environment": loeo_per_env,
        }
    metrics_out["ood"] = ood

    # TTT evaluation on the post-warmup tail
    warmup = int(cfg["warmup"])
    n_stream = len(flat_stream)
    tail = slice(warmup, n_stream)
    if n_stream > warmup and len(set(groups_stream[tail].tolist())) >= 2:
        boot = metrics.bootstrap_mean_diff(
            ttt_err[tail], frozen_err[tail], groups_stream[tail],
            int(cfg["bootstrap"]), int(cfg["seed"]),
        )
        ttt_ok = boot["ci95_high"] < 0
        ttt_status = PASS if ttt_ok else FAIL
        ttt_measured = {
            "n_stream": n_stream, "n_tail": n_stream - warmup,
            "n_tail_groups": int(len(set(groups_stream[tail].tolist()))),
            "frozen_mse_tail": float(np.mean(frozen_err[tail])),
            "ttt_mse_tail": float(np.mean(ttt_err[tail])),
            "ttt_minus_frozen": boot,
        }
        ttt_evidence = (
            f"tail {n_stream - warmup} 行；frozen={ttt_measured['frozen_mse_tail']:.4f}, "
            f"TTT={ttt_measured['ttt_mse_tail']:.4f}, "
            f"diff 95% CI=[{boot['ci95_low']:.4f}, {boot['ci95_high']:.4f}]"
        )
        ttt_remediation = (
            "若 CI 跨 0，则当前数据不足以证明 TTT 收益；检查流长度/轨迹数与超参。"
            if not ttt_ok else "—"
        )
    else:
        ttt_status = INCONCLUSIVE
        ttt_measured = {"n_stream": n_stream, "warmup": warmup, "n_tail": n_stream - warmup,
                        "n_tail_groups": 0,
                        "note": "需要 target_stream 行数 > warmup 且 tail 至少 2 条轨迹"}
        ttt_evidence = ttt_measured["note"]
        ttt_remediation = "加长 target_stream 或降低 warmup（需用户确认）。"
    checks.append(_make_check(
        "eval.ttt_improvement", "target_stream 上 TTT 是否降低误差",
        ttt_status, SEVERITY_GATE, ttt_measured, "配对 bootstrap 95% CI 上界 < 0",
        ttt_evidence, ttt_remediation,
    ))
    metrics_out["ttt_stream"] = {
        "frozen_mse_all": float(np.mean(frozen_err)),
        "ttt_mse_all": float(np.mean(ttt_err)),
        **{k: v for k, v in ttt_measured.items() if k not in ("n_stream",)},
    }

    # OOD check
    if np.isfinite(auroc):
        ood_ok = (auroc >= float(cfg["min_ood_auroc"]) and
                  target_flag >= float(cfg["min_target_flag_rate"]))
        ood_status = PASS if ood_ok else FAIL
        ood_evidence = (
            f"AUROC={auroc:.4f}, source_flag={source_flag:.4f}, "
            f"target_flag={target_flag:.4f}"
        )
        ood_remediation = (
            "若 AUROC 或目标标记率不足，残差门禁不能区分偏移；检查 shift 是否真实存在或阈值来源。"
            if not ood_ok else "—"
        )
    else:
        ood_status = INCONCLUSIVE
        ood_evidence = "只有一类样本或空样本，AUROC 未定义。"
        ood_remediation = "补充 source_cal 与 target_stream 样本。"
    checks.append(_make_check(
        "eval.ood_separation", "OOD 残差门禁是否分开源校准流与目标流",
        ood_status, SEVERITY_GATE,
        {"auroc": ood["auroc"], "source_flag_rate": source_flag,
         "target_flag_rate": target_flag, "threshold": threshold},
        {"min_ood_auroc": cfg["min_ood_auroc"],
         "min_target_flag_rate": cfg["min_target_flag_rate"]},
        ood_evidence, ood_remediation,
    ))

    # Held-out target_eval: frozen vs adapted-final
    Xev = _features(flat_eval, vocab, dim)
    Yev = np.stack([r["next_state"] for r in flat_eval])
    ev_frozen_err = _row_mse(Xev @ theta_src, Yev)
    ev_ttt_err = _row_mse(Xev @ theta_ttt, Yev)
    if len(flat_eval) > 0 and len(set(groups_eval.tolist())) >= 2:
        boot_ev = metrics.bootstrap_mean_diff(
            ev_ttt_err, ev_frozen_err, groups_eval,
            int(cfg["bootstrap"]), int(cfg["seed"]) + 1,
        )
        ev_ok = boot_ev["ci95_high"] < 0
        ev_status = PASS if ev_ok else FAIL
        ev_measured = {
            "n_rows": len(flat_eval),
            "n_trajectories": int(len(set(groups_eval.tolist()))),
            "frozen_mse": float(np.mean(ev_frozen_err)),
            "adapted_mse": float(np.mean(ev_ttt_err)),
            "adapted_minus_frozen": boot_ev,
        }
        ev_evidence = (
            f"n={len(flat_eval)}, frozen={ev_measured['frozen_mse']:.4f}, "
            f"adapted={ev_measured['adapted_mse']:.4f}, "
            f"diff 95% CI=[{boot_ev['ci95_low']:.4f}, {boot_ev['ci95_high']:.4f}]"
        )
        ev_remediation = (
            "若未见持续优势，说明适应未迁移到留出目标轨迹；检查轨迹划分与漂移持续性。"
            if not ev_ok else "—"
        )
    else:
        ev_status = INCONCLUSIVE
        ev_measured = {"n_rows": len(flat_eval),
                       "n_trajectories": int(len(set(groups_eval.tolist()))),
                       "note": "target_eval 需要至少 2 条轨迹"}
        ev_evidence = ev_measured["note"]
        ev_remediation = "补充留出的目标轨迹。"
    checks.append(_make_check(
        "eval.target_eval_adaptation", "适应后模型在 target_eval 上是否保持优势",
        ev_status, SEVERITY_GATE, ev_measured, "配对 bootstrap 95% CI 上界 < 0",
        ev_evidence, ev_remediation,
    ))
    metrics_out["target_eval"] = {
        "n_rows": len(flat_eval),
        "frozen_mse": float(np.mean(ev_frozen_err)) if len(flat_eval) else float("nan"),
        "adapted_mse": float(np.mean(ev_ttt_err)) if len(flat_eval) else float("nan"),
        "frozen_cosine": (metrics.cosine_mean(Xev @ theta_src, Yev)
                          if len(flat_eval) else float("nan")),
        "adapted_cosine": (metrics.cosine_mean(Xev @ theta_ttt, Yev)
                           if len(flat_eval) else float("nan")),
    }

    overall, code = _summarize(checks)
    return _assemble(parsed, cfg, checks, metrics_out, overall, code,
                     data_source, synthetic, vocab_list, vocab_stats)


def _reason_counts(dropped: Sequence[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in dropped:
        reason = str(item.get("reason"))
        out[reason] = out.get(reason, 0) + 1
    return out


def _assemble(
    parsed: dict[str, Any],
    cfg: dict[str, Any],
    checks: list[dict[str, Any]],
    metrics_out: dict[str, Any],
    overall: str,
    exit_code: int,
    data_source: str,
    synthetic: bool,
    vocab_list: list[str],
    vocab_stats: dict[str, Any],
) -> dict[str, Any]:
    records = parsed["records"]
    traj_sets = {role: {r["trajectory_id"] for r in _rows_by_role(records, role)} for role in ROLES}
    return {
        "meta": {
            "data_source": data_source,
            "synthetic": bool(synthetic),
            "experiment_kind": "p9_real_stream_gate",
            "closed_loop": False,
            "n_records": len(records),
            "n_dropped": parsed.get("n_dropped", 0),
            "vector_dims": parsed.get("vector_dims", []),
            "role_rows": {role: len(_rows_by_role(records, role)) for role in ROLES},
            "role_trajectories": {role: len(traj_sets[role]) for role in ROLES},
            "action_vocabulary": vocab_list,
            "unseen_by_role": vocab_stats,
        },
        "config": cfg,
        "threshold_note": THRESHOLD_NOTE,
        "checks": checks,
        "metrics": metrics_out,
        "overall_status": overall,
        "exit_code": exit_code,
    }


# --------------------------------------------------------------------------- #
# Built-in synthetic fixture
# --------------------------------------------------------------------------- #

_FIXTURE_ACTIONS = ("search", "click", "scroll", "submit", "open")


def build_fixture_stream(
    seed: int = 0,
    dim: int = 8,
    n_actions: int = 4,
    source_var: float = 0.12,
    shift: float = 0.6,
    noise: float = 0.05,
) -> dict[str, Any]:
    """Synthetic four-role stream (marked synthetic; pipeline validation only)."""
    rng = np.random.default_rng(seed)
    A, B0 = p9.make_env_params(rng, dim, n_actions)
    actions = list(_FIXTURE_ACTIONS[:n_actions])
    records: list[dict[str, Any]] = []

    def _add(role: str, trajs: list[dict[str, np.ndarray]], prefix: str,
             env_prefix: str) -> None:
        for ti, traj in enumerate(trajs):
            tid = f"{prefix}-{ti}"
            env_id = env_prefix
            for step, a in enumerate(traj["actions"]):
                records.append({
                    "stream": role,
                    "trajectory_id": tid,
                    "environment_id": env_id,
                    "step": int(step),
                    "action": actions[int(a)],
                    "state": traj["states"][step].tolist(),
                    "next_state": traj["states"][step + 1].tolist(),
                    "timestamp": f"2026-01-01T00:{ti:02d}:{step:02d}Z",
                })

    source_envs = [p9.sample_action_effects(rng, B0, source_var) for _ in range(2)]
    for ei, B_env in enumerate(source_envs):
        _add("source_train",
             p9.generate_trajectories(rng, A, B_env, 2, 10, dim, noise),
             f"src-train-{ei}", f"src-env-{ei}")
    for ei, B_env in enumerate(source_envs):
        _add("source_cal",
             p9.generate_trajectories(rng, A, B_env, 2, 10, dim, noise),
             f"src-cal-{ei}", f"src-env-{ei}")

    B_target = p9.sample_action_effects(rng, B0, shift)
    _add("target_stream",
         p9.generate_trajectories(rng, A, B_target, 6, 12, dim, noise),
         "tgt-stream", "tgt-env-0")
    _add("target_eval",
         p9.generate_trajectories(rng, A, B_target, 3, 12, dim, noise),
         "tgt-eval", "tgt-env-0")

    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    parsed = parse_stream(lines)
    return parsed


# --------------------------------------------------------------------------- #
# Markdown and CLI
# --------------------------------------------------------------------------- #

def _render_md(report: dict[str, Any], reproduction: str) -> str:
    meta = report["meta"]
    cfg = report["config"]
    m = report["metrics"]
    lines = [
        f"# P9 真实迁移流门禁（{meta['data_source']}）", "",
        f"- synthetic: `{meta['synthetic']}`；closed_loop: `{meta['closed_loop']}`",
        f"- overall_status: **{report['overall_status']}**；exit_code: `{report['exit_code']}`",
        f"- 记录数: {meta['n_records']}；丢弃: {meta['n_dropped']}；维度: {meta['vector_dims']}",
        f"- 各角色行数: {meta['role_rows']}",
        f"- 各角色轨迹数: {meta['role_trajectories']}",
        f"- 动作词表（仅 source_train）: {meta['action_vocabulary']}",
        f"- 复现: `{reproduction}`", "",
        "## 检查", "",
        "| 检查 | 状态 | 证据 |",
        "|---|---|---|",
    ]
    for c in report["checks"]:
        lines.append(f"| {c['id']} | **{c['status']}** | {c['evidence']} |")
    lines += ["", "## 指标", ""]
    if "ood" in m:
        o = m["ood"]
        lines += [
            "| OOD 指标 | 值 |", "|---|---:|",
            f"| AUROC | {o['auroc']:.4f} |",
            f"| threshold_p95_source | {o['threshold_p95_source']:.4f} |",
            f"| threshold_source | {o.get('threshold_source', 'pooled_source_cal')} |",
            f"| pooled_threshold_p95 | {o.get('pooled_threshold_p95', o['threshold_p95_source']):.4f} |",
            f"| source_flag_rate | {o['source_flag_rate']:.4f} |",
            f"| target_flag_rate | {o['target_flag_rate']:.4f} |",
            "",
        ]
    if "ttt_stream" in m:
        ts = m["ttt_stream"]
        lines += [
            "| target_stream TTT | 值 |", "|---|---:|",
            f"| frozen_mse_tail | {ts.get('frozen_mse_tail', float('nan')):.4f} |",
            f"| ttt_mse_tail | {ts.get('ttt_mse_tail', float('nan')):.4f} |",
            "",
        ]
    if "target_eval" in m:
        te = m["target_eval"]
        lines += [
            "| target_eval | 值 |", "|---|---:|",
            f"| frozen_mse | {te['frozen_mse']:.4f} |",
            f"| adapted_mse | {te['adapted_mse']:.4f} |",
            f"| frozen_cosine | {te['frozen_cosine']:.4f} |",
            f"| adapted_cosine | {te['adapted_cosine']:.4f} |",
            "",
        ]
    lines += ["## 阈值说明", "", report["threshold_note"], "",
              "## 协议边界", "",
              "- 只消费预计算向量；不调用外部模型，不生成嵌入。",
              "- teacher-forced 仅用于单步评估；不选动作、不控制 Agent、不执行闭环。",
              "- `target_stream` 按轨迹首次出现顺序 + step 排序后预序列更新；"
              "先预测再观察，不读取未来行。",
              "- 合成 fixture 只证明管线可运行；真实结论需真实流数据与校准阈值。",
              ""]
    return "\n".join(lines)


def write_gate(out_dir: Path, tag: str, report: dict[str, Any],
               reproduction: str) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = reporting.timestamp_now()
    base = f"p9_real_stream_gate_{tag}_{ts}"
    json_path = out_dir / f"{base}.json"
    md_path = out_dir / f"{base}.md"
    report["meta"]["timestamp"] = ts
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")
    md_path.write_text(_render_md(report, reproduction), encoding="utf-8")
    return {"json": json_path, "md": md_path}


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P9 real transition-stream gate (NumPy only)")
    p.add_argument("--data", type=Path, help="P9 stream JSONL (four roles)")
    p.add_argument("--fixture", action="store_true", help="built-in synthetic fixture")
    p.add_argument("--config", type=Path, help="threshold JSON override")
    p.add_argument("--calibration", choices=("pooled", "loeo"), default=None,
                   help="OOD threshold reference: pooled source_cal p95 (default) "
                        "or leave-one-environment-out p95 (requires >=2 source envs)")
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    p.add_argument("--tag", default=None)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    user_config: Optional[dict[str, Any]] = None
    config_source: Optional[str] = None
    if args.config is not None:
        user_config = json.loads(args.config.read_text(encoding="utf-8"))
        config_source = str(args.config)
    if args.calibration is not None:
        user_config = dict(user_config or {})
        user_config["calibration"] = args.calibration
        config_source = config_source or "--calibration"

    if args.fixture:
        parsed = build_fixture_stream()
        data_source = "built_in_synthetic_fixture"
        synthetic = True
        tag = args.tag or "fixture"
    else:
        if args.data is None:
            raise SystemExit("either --data or --fixture must be supplied")
        parsed = parse_stream(args.data)
        data_source = str(args.data)
        synthetic = False
        tag = args.tag or "input"

    report = evaluate_gate(parsed, user_config, data_source=data_source,
                           synthetic=synthetic)
    report["meta"]["config_source"] = config_source or "default_thresholds"
    reproduction = (
        f"python3 -m atb.p9_real_stream "
        f"{'--fixture' if args.fixture else '--data ' + str(args.data)} "
        f"{'--config ' + str(args.config) if args.config else ''} "
        f"{'--calibration ' + args.calibration if args.calibration else ''} "
        f"--out-dir {args.out_dir}"
    )
    paths = write_gate(args.out_dir, tag, report, reproduction)
    print(json.dumps({
        "json": str(paths["json"]),
        "md": str(paths["md"]),
        "overall_status": report["overall_status"],
        "exit_code": report["exit_code"],
        "n_checks": len(report["checks"]),
    }, ensure_ascii=False, indent=2))
    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
