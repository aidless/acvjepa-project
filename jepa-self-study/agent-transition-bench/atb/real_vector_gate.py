"""P8 core: real vector evaluation gate (offline, NumPy-only, no external model).

The gate groups checks into four families:

1. **Data and split blockers** (severity BLOCK): required fields, finite
   vectors, dimension consistency, duplicate trajectory/step keys, next-state
   presence, train/test trajectory overlap, optional time order, minimum
   sample / trajectory counts.
2. **Vector health** (BLOCK or WARN per config): state spread, effective rank
   (participation ratio), pairwise cosine distribution, near-duplicate ratio.
3. **Prediction validity**: required strong baselines present, finite main
   metrics, action-conditioned vs state-only gain judged by a trajectory-level
   paired bootstrap; insufficient evidence returns INCONCLUSIVE rather than
   PASS. Optional neural / SIGReg inputs are SKIP when absent; SIGReg is a
   collapse reference only and never replaces the prediction-gain gate.
4. **Action / tool coverage**: unseen action/tool ratios and all-zero one-hot
   ratio; unseen categories are marked explicitly, never treated as normal.

Statuses: PASS, FAIL, WARN, BLOCK, SKIP, INCONCLUSIVE. Overall precedence:
BLOCK > FAIL > WARN/INCONCLUSIVE > PASS. Exit codes: PASS=0, WARN=0, FAIL=1,
BLOCKED=2.

All default thresholds are teaching / CI placeholders that must be calibrated
against real data and the task; they are not universal scientific standards.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from . import metrics as metrics_mod
from . import p5_neural_jepa as p5

# --------------------------------------------------------------------------- #
# Status / severity model
# --------------------------------------------------------------------------- #

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"
BLOCK = "BLOCK"
SKIP = "SKIP"
INCONCLUSIVE = "INCONCLUSIVE"

SEVERITY_BLOCK = "BLOCK"
SEVERITY_WARN = "WARN"

THRESHOLD_NOTE = (
    "阈值为教学 / CI 占位默认值，需按真实数据与任务校准；不构成通用科学标准。"
)

DEFAULT_CONFIG: dict[str, Any] = {
    # Data blockers
    "min_rows": 8,
    "min_trajectories": 3,
    "check_time_order": True,
    # Vector health
    "min_state_std": 0.05,
    "min_eff_rank": 1.5,
    "max_mean_cosine": 0.95,
    "max_duplicate_ratio": 0.05,
    "duplicate_cosine": 0.999,
    # Prediction
    "min_cosine_gain": 0.0,
    "min_bootstrap_trajectories": 2,
    "required_baselines": ["global_mean", "identity", "state_only_ridge", "action_ridge"],
    # Coverage
    "max_unseen_action_ratio": 0.10,
    "max_unseen_tool_ratio": 0.10,
    "max_zero_onehot_ratio": 0.20,
    # Per-check severity override: health checks may be BLOCK or WARN.
    "severity": {
        "state_spread": SEVERITY_WARN,
        "effective_rank": SEVERITY_WARN,
        "mean_pairwise_cosine": SEVERITY_WARN,
        "duplicate_ratio": SEVERITY_WARN,
        "unseen_action": SEVERITY_WARN,
        "unseen_tool": SEVERITY_WARN,
        "zero_onehot": SEVERITY_WARN,
    },
}


def _merge_config(user: Optional[dict[str, Any]]) -> dict[str, Any]:
    cfg = {**DEFAULT_CONFIG}
    if user:
        for key, value in user.items():
            if key == "severity" and isinstance(value, dict):
                cfg["severity"] = {**cfg["severity"], **value}
            else:
                cfg[key] = value
    return cfg


def _make_check(
    check_id: str,
    name: str,
    status: str,
    severity: str,
    measured: Any,
    threshold: Any,
    evidence: str,
    remediation: str,
) -> dict[str, Any]:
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


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _state_matrix(records: list[dict[str, Any]]) -> Optional[np.ndarray]:
    states = [r["state"] for r in records if r.get("state") is not None]
    if not states:
        return None
    return np.stack(states)


def _scalar_metric(method_block: Optional[dict[str, Any]], key: str) -> Optional[float]:
    if not method_block or key not in method_block:
        return None
    value = method_block[key]
    if isinstance(value, dict):
        value = value.get("mean")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


# --------------------------------------------------------------------------- #
# Group 1: data and split blockers
# --------------------------------------------------------------------------- #

def _data_checks(records: list[dict[str, Any]], metrics: dict[str, Any],
                cfg: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    # Required fields
    missing: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        for field in ("trajectory_id", "state", "next_state"):
            if rec.get(field) is None:
                missing.append({"row": i, "field": field})
    checks.append(_make_check(
        "data.required_fields", "必需字段完整（轨迹 id / 状态 / 下一状态）",
        BLOCK if missing else PASS, SEVERITY_BLOCK,
        {"missing": missing, "n_rows": len(records)},
        "trajectory_id, state, next_state 均存在",
        f"缺失 {len(missing)} 处字段。" if missing else "所有记录含必需字段。",
        "补齐轨迹 id 与预计算状态 / 下一状态向量；无向量时不应进入向量评测门禁。"
        if missing else "—",
    ))

    # Finite vectors
    non_finite: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        for field in ("state", "next_state"):
            vec = rec.get(field)
            if vec is not None and not np.all(np.isfinite(np.asarray(vec, dtype=float))):
                non_finite.append({"row": i, "field": field})
    checks.append(_make_check(
        "data.finite_vectors", "向量无 NaN / Inf",
        BLOCK if non_finite else PASS, SEVERITY_BLOCK,
        {"non_finite": non_finite}, "state / next_state 全部有限",
        f"{len(non_finite)} 处非有限向量。" if non_finite else "向量全部有限。",
        "剔除或修复含 NaN / Inf 的记录后重跑门禁。" if non_finite else "—",
    ))

    # Dimension consistency
    dims = {int(np.asarray(r["state"], dtype=float).shape[0])
            for r in records if r.get("state") is not None}
    dims |= {int(np.asarray(r["next_state"], dtype=float).shape[0])
             for r in records if r.get("next_state") is not None}
    consistent = len(dims) <= 1
    checks.append(_make_check(
        "data.dimension_consistent", "向量维度一致",
        BLOCK if not consistent else PASS, SEVERITY_BLOCK,
        {"dimensions": sorted(dims)}, "单一固定维度",
        f"观测到维度集合 {sorted(dims)}。" if not consistent else f"维度 {sorted(dims)} 一致。",
        "统一向量维度或分维度建模；禁止混维进入同一评测。" if not consistent else "—",
    ))

    # Duplicate (trajectory_id, step)
    seen: set[tuple[Any, Any]] = set()
    duplicates: list[dict[str, Any]] = []
    no_step_count = 0
    for i, rec in enumerate(records):
        step = rec.get("step")
        if step is None:
            no_step_count += 1
            continue
        key = (rec.get("trajectory_id"), step)
        if key in seen:
            duplicates.append({"row": i, "trajectory_id": rec.get("trajectory_id"),
                               "step": step})
        seen.add(key)
    checks.append(_make_check(
        "data.duplicate_step_keys", "(轨迹 id, step) 无重复",
        BLOCK if duplicates else PASS, SEVERITY_BLOCK,
        {"duplicates": duplicates, "rows_without_step": no_step_count},
        "每个 (trajectory_id, step) 唯一",
        f"重复键 {len(duplicates)} 个。" if duplicates else "步骤键唯一。",
        "去除重复步骤记录或补齐 step 序号。" if duplicates else "—",
    ))

    # Split leakage
    split = metrics.get("split") or {}
    train_ids = split.get("train_trajectories")
    test_ids = split.get("test_trajectories")
    if train_ids is None or test_ids is None:
        checks.append(_make_check(
            "data.split_no_leakage", "train / test 轨迹不重叠",
            SKIP, SEVERITY_BLOCK, {"train_trajectories": None, "test_trajectories": None},
            "训练与测试轨迹 id 集合不相交",
            "未提供切分轨迹 id；泄漏检查跳过。",
            "接入带 split 轨迹 id 的评测产物后启用本检查。",
        ))
    else:
        overlap = sorted(set(train_ids) & set(test_ids))
        checks.append(_make_check(
            "data.split_no_leakage", "train / test 轨迹不重叠",
            BLOCK if overlap else PASS, SEVERITY_BLOCK,
            {"overlap": overlap, "n_train": len(train_ids), "n_test": len(test_ids)},
            "交集为空",
            f"重叠轨迹 {overlap}。" if overlap else "训练 / 测试轨迹不相交。",
            "按轨迹整体切分；同一 trajectory_id 不得跨 train/test。" if overlap else "—",
        ))

    # Time order (optional)
    if cfg.get("check_time_order", True):
        by_traj: dict[Any, list[dict[str, Any]]] = {}
        for rec in records:
            by_traj.setdefault(rec.get("trajectory_id"), []).append(rec)
        order_violations: list[dict[str, Any]] = []
        has_timestamp = any(r.get("timestamp") is not None for r in records)
        for traj, group in by_traj.items():
            stamps = [r.get("timestamp") for r in group]
            if any(s is None for s in stamps):
                continue
            ordered = sorted(group, key=lambda r: (str(r.get("timestamp")),
                                                   r.get("step") if r.get("step") is not None else 10 ** 9))
            if [r["timestamp"] for r in ordered] != [r["timestamp"] for r in group]:
                order_violations.append({"trajectory_id": traj})
        if not has_timestamp:
            checks.append(_make_check(
                "data.time_order", "轨迹内时间顺序单调",
                SKIP, SEVERITY_BLOCK, {"violations": []}, "时间戳单调不减",
                "记录无时间戳；时间顺序检查跳过。", "提供时间戳后启用。",
            ))
        else:
            checks.append(_make_check(
                "data.time_order", "轨迹内时间顺序单调",
                BLOCK if order_violations else PASS, SEVERITY_BLOCK,
                {"violations": order_violations}, "时间戳单调不减",
                f"顺序异常轨迹 {len(order_violations)} 条。" if order_violations
                else "轨迹内时间顺序正常。",
                "按时间戳 / step 重排记录。" if order_violations else "—",
            ))

    # Sample size
    traj_ids = {r.get("trajectory_id") for r in records}
    n_rows, n_traj = len(records), len(traj_ids)
    size_ok = n_rows >= cfg["min_rows"] and n_traj >= cfg["min_trajectories"]
    checks.append(_make_check(
        "data.sample_size", "样本量 / 轨迹量达到下限",
        BLOCK if not size_ok else PASS, SEVERITY_BLOCK,
        {"n_rows": n_rows, "n_trajectories": n_traj},
        f"rows ≥ {cfg['min_rows']}，trajectories ≥ {cfg['min_trajectories']}",
        f"rows={n_rows}，trajectories={n_traj}。",
        "补充轨迹与步骤记录；样本不足时结论应标 INCONCLUSIVE，不得宣称泛化。"
        if not size_ok else "—",
    ))
    return checks


# --------------------------------------------------------------------------- #
# Group 2: vector health
# --------------------------------------------------------------------------- #

def _health_checks(records: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    states = _state_matrix(records)
    if states is None or len(states) == 0:
        for check_id, name in (
            ("health.state_spread", "状态向量离散度"),
            ("health.effective_rank", "嵌入有效秩"),
            ("health.mean_pairwise_cosine", "成对余弦相似度分布"),
            ("health.duplicate_ratio", "近重复向量比例"),
        ):
            checks.append(_make_check(
                check_id, name, SKIP, SEVERITY_WARN, None, "—",
                "无状态向量；健康检查跳过。", "提供预计算状态向量后启用。",
            ))
        return checks

    severity = cfg["severity"]

    # State spread: mean per-dimension standard deviation.
    stds = np.std(states, axis=0)
    mean_std = float(np.mean(stds))
    spread_ok = mean_std >= cfg["min_state_std"]
    spread_status = PASS if spread_ok else (FAIL if severity["state_spread"] == SEVERITY_BLOCK else WARN)
    checks.append(_make_check(
        "health.state_spread", "状态向量离散度（坍塌检测）",
        spread_status, severity["state_spread"],
        {"mean_per_dim_std": mean_std}, f"≥ {cfg['min_state_std']}",
        f"平均逐维标准差 {mean_std:.4f}。",
        "检查编码器是否输出近常数向量；增加多样性或解除坍塌正则过强。"
        if not spread_ok else "—",
    ))

    # Effective rank (participation ratio).
    eff_rank = p5.participation_ratio(states)
    rank_ok = np.isfinite(eff_rank) and eff_rank >= cfg["min_eff_rank"]
    rank_status = PASS if rank_ok else (FAIL if severity["effective_rank"] == SEVERITY_BLOCK else WARN)
    checks.append(_make_check(
        "health.effective_rank", "嵌入有效秩（participation ratio）",
        rank_status, severity["effective_rank"],
        {"effective_rank": eff_rank}, f"≥ {cfg['min_eff_rank']}",
        f"有效秩 {eff_rank:.4f}。",
        "有效秩过低提示表示坍塌；检查方差 / 协方差正则与编码器容量。"
        if not rank_ok else "—",
    ))

    # Pairwise cosine (off-diagonal mean).
    if len(states) >= 2:
        sims = metrics_mod.cosine_matrix(states, states)
        n = sims.shape[0]
        off = sims[~np.eye(n, dtype=bool)]
        mean_cos = float(np.mean(off))
    else:
        mean_cos = float("nan")
    cos_ok = not np.isfinite(mean_cos) or mean_cos <= cfg["max_mean_cosine"]
    cos_status = PASS if cos_ok else (FAIL if severity["mean_pairwise_cosine"] == SEVERITY_BLOCK else WARN)
    checks.append(_make_check(
        "health.mean_pairwise_cosine", "成对余弦相似度（近常数检测）",
        cos_status, severity["mean_pairwise_cosine"],
        {"mean_off_diagonal_cosine": mean_cos}, f"≤ {cfg['max_mean_cosine']}",
        f"平均离对角余弦 {mean_cos:.4f}。",
        "余弦普遍接近 1 提示向量近常数；核对输入分布与归一化。"
        if not cos_ok else "—",
    ))

    # Near-duplicate ratio.
    if len(states) >= 2:
        sims = metrics_mod.cosine_matrix(states, states)
        n = sims.shape[0]
        dup_mask = np.zeros(n, dtype=bool)
        for i in range(n):
            others = np.delete(sims[i], i)
            if np.any(others >= cfg["duplicate_cosine"]):
                dup_mask[i] = True
        dup_ratio = float(np.mean(dup_mask))
    else:
        dup_ratio = 0.0
    dup_ok = dup_ratio <= cfg["max_duplicate_ratio"]
    dup_status = PASS if dup_ok else (FAIL if severity["duplicate_ratio"] == SEVERITY_BLOCK else WARN)
    checks.append(_make_check(
        "health.duplicate_ratio", "近重复向量比例",
        dup_status, severity["duplicate_ratio"],
        {"duplicate_ratio": dup_ratio, "cosine_threshold": cfg["duplicate_cosine"]},
        f"≤ {cfg['max_duplicate_ratio']}",
        f"近重复比例 {dup_ratio:.4f}。",
        "重复行过多会虚高相似度；去除重复步骤或重复样本。" if not dup_ok else "—",
    ))
    return checks


# --------------------------------------------------------------------------- #
# Group 3: prediction validity
# --------------------------------------------------------------------------- #

def _prediction_checks(records: list[dict[str, Any]], metrics: dict[str, Any],
                      cfg: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    methods = metrics.get("methods") or {}

    # Required baselines present.
    required = cfg["required_baselines"]
    missing_baselines = [m for m in required if m not in methods]
    if not methods:
        checks.append(_make_check(
            "prediction.baselines_present", "强基线齐备（global mean / identity / state-only / action-conditioned）",
            SKIP, SEVERITY_WARN, {"present": []},
            f"包含 {required}",
            "未提供 metrics；基线检查跳过，不伪造数值。",
            "接入评测产物（含基线方法）后启用本检查。",
        ))
    elif missing_baselines:
        checks.append(_make_check(
            "prediction.baselines_present", "强基线齐备",
            INCONCLUSIVE, SEVERITY_WARN,
            {"missing": missing_baselines, "present": sorted(methods.keys())},
            f"包含 {required}",
            f"缺少基线 {missing_baselines}；无法判断条件增益。",
            "补齐 Ridge / kNN / global mean / identity 基线后再评预测增益。",
        ))
    else:
        checks.append(_make_check(
            "prediction.baselines_present", "强基线齐备",
            PASS, SEVERITY_WARN,
            {"present": sorted(methods.keys())}, f"包含 {required}",
            "全部要求基线存在。", "—",
        ))

    # Main metrics finite for the action-conditioned method.
    action_block = methods.get("action_ridge")
    if not methods:
        checks.append(_make_check(
            "prediction.main_metrics_finite", "主指标有限（cosine / MSE / hit@5）",
            SKIP, SEVERITY_WARN, None, "cosine, mse, hit_at_5 有限",
            "未提供 metrics；主指标检查跳过。", "—",
        ))
    elif action_block is None:
        checks.append(_make_check(
            "prediction.main_metrics_finite", "主指标有限（cosine / MSE / hit@5）",
            SKIP, SEVERITY_WARN, None, "cosine, mse, hit_at_5 有限",
            "无 action_ridge 结果；主指标检查跳过。", "—",
        ))
    else:
        finite = {k: _scalar_metric(action_block, k) for k in ("cosine", "mse", "hit_at_5")}
        all_finite = all(v is not None for v in finite.values())
        checks.append(_make_check(
            "prediction.main_metrics_finite", "主指标有限（cosine / MSE / hit@5）",
            PASS if all_finite else FAIL, SEVERITY_WARN,
            finite, "cosine, mse, hit_at_5 有限",
            "主指标全部有限。" if all_finite else "存在非有限主指标。",
            "排查预测输出是否含 NaN / Inf；修复训练或评估管线。"
            if not all_finite else "—",
        ))

    # Action vs state-only gain, trajectory-level bootstrap.
    state_cos = _scalar_metric(methods.get("state_only_ridge"), "cosine")
    action_cos = _scalar_metric(methods.get("action_ridge"), "cosine")
    bootstrap = metrics.get("bootstrap_trajectory") or {}
    n_test_traj = metrics.get("n_test_trajectories")
    if state_cos is None or action_cos is None:
        checks.append(_make_check(
            "prediction.action_vs_state_gain", "动作条件相对状态-only 的轨迹级增益",
            SKIP, SEVERITY_WARN,
            {"state_only_cosine": state_cos, "action_cosine": action_cos},
            "动作条件余弦 ≥ 状态-only，且轨迹级 CI 下界 > 0",
            "缺少 state-only 或 action 基线余弦；增益检查跳过。", "—",
        ))
    elif n_test_traj is not None and n_test_traj < cfg["min_bootstrap_trajectories"]:
        checks.append(_make_check(
            "prediction.action_vs_state_gain", "动作条件相对状态-only 的轨迹级增益",
            INCONCLUSIVE, SEVERITY_WARN,
            {"state_only_cosine": state_cos, "action_cosine": action_cos,
             "n_test_trajectories": n_test_traj},
            f"测试轨迹 ≥ {cfg['min_bootstrap_trajectories']}，CI 下界 > 0",
            f"测试轨迹 {n_test_traj} 条，低于下限；证据不足。",
            "补充测试轨迹后再判断增益；当前不得记为 PASS。",
        ))
    else:
        gain = action_cos - state_cos
        ci_low = bootstrap.get("ci95_low")
        ci_high = bootstrap.get("ci95_high")
        unit = bootstrap.get("unit")
        ci_available = ci_low is not None and ci_high is not None
        evidence = {
            "state_only_cosine": state_cos, "action_cosine": action_cos,
            "cosine_gain": gain, "ci95_low": ci_low, "ci95_high": ci_high,
            "bootstrap_unit": unit,
        }
        if unit != "trajectory":
            checks.append(_make_check(
                "prediction.action_vs_state_gain", "轨迹级 paired bootstrap 增益",
                INCONCLUSIVE, SEVERITY_WARN, evidence,
                "bootstrap 单位为 trajectory（整轨迹重采样）",
                f"bootstrap 单位为 {unit!r}；行级重采样仅可作 row_auxiliary。",
                "改用整轨迹 cluster bootstrap 后再判定增益。",
            ))
        elif not ci_available:
            checks.append(_make_check(
                "prediction.action_vs_state_gain", "动作条件增益（轨迹级 CI）",
                INCONCLUSIVE, SEVERITY_WARN, evidence,
                "CI 下界 > 0 且增益 ≥ 最小增益",
                "缺少 bootstrap CI；证据不足。", "补充轨迹级配对 bootstrap。",
            ))
        elif ci_low > 0 and gain >= cfg["min_cosine_gain"]:
            checks.append(_make_check(
                "prediction.action_vs_state_gain", "动作条件增益（轨迹级 CI）",
                PASS, SEVERITY_WARN, evidence,
                f"CI 下界 > 0 且增益 ≥ {cfg['min_cosine_gain']}",
                f"增益 {gain:.4f}，CI=[{ci_low:.4f}, {ci_high:.4f}]（轨迹级）。", "—",
            ))
        elif ci_low <= 0 <= ci_high or abs(gain) < 1e-12:
            checks.append(_make_check(
                "prediction.action_vs_state_gain", "动作条件增益（轨迹级 CI）",
                INCONCLUSIVE, SEVERITY_WARN, evidence,
                "CI 下界 > 0",
                f"CI 跨 0：[{ci_low:.4f}, {ci_high:.4f}]；增益不显著。",
                "扩大测试轨迹或动作覆盖；当前结论标 INCONCLUSIVE。",
            ))
        else:
            checks.append(_make_check(
                "prediction.action_vs_state_gain", "动作条件增益（轨迹级 CI）",
                FAIL, SEVERITY_WARN, evidence,
                f"增益 ≥ {cfg['min_cosine_gain']} 且 CI 下界 > 0",
                f"增益 {gain:.4f} 为负或不足；CI=[{ci_low:.4f}, {ci_high:.4f}]。",
                "检查动作特征、留出类别覆盖与预测器容量；不得宣称动作条件有效。",
            ))

    # Optional neural metrics (P5 reuse).
    neural = metrics.get("neural")
    if not neural or not neural.get("enabled"):
        checks.append(_make_check(
            "prediction.neural_optional", "可选神经编码器指标（P5 复用）",
            SKIP, SEVERITY_WARN, None, "神经指标存在且有限",
            "未提供 / 未运行神经模型；检查跳过，不伪造数值。", "—",
        ))
    else:
        nmetrics = neural.get("metrics") or {}
        finite = all(_scalar_metric(nmetrics, k) is not None for k in
                     ("mse", "cosine", "var_ratio", "eff_rank", "probe_r2", "hit_at_5"))
        checks.append(_make_check(
            "prediction.neural_optional", "可选神经编码器指标（P5 复用）",
            PASS if finite else FAIL, SEVERITY_WARN,
            {"neural_metrics": nmetrics}, "神经主指标有限",
            "神经指标有限。" if finite else "神经指标存在非有限值。",
            "排查神经训练损失 / 嵌入输出。" if not finite else "—",
        ))

    # SIGReg reference only.
    sigreg = metrics.get("sigreg")
    if sigreg is None:
        checks.append(_make_check(
            "prediction.sigreg_reference", "SIGReg 坍塌参考（不替代预测增益门禁）",
            SKIP, SEVERITY_WARN, None, "—",
            "未提供 SIGReg 结果；参考检查跳过。", "—",
        ))
    else:
        checks.append(_make_check(
            "prediction.sigreg_reference", "SIGReg 坍塌参考（不替代预测增益门禁）",
            PASS, SEVERITY_WARN, {"sigreg": sigreg}, "仅作正则 / 坍塌参考",
            "SIGReg 指标已记录；它不替代预测增益门禁。", "—",
        ))
    return checks


# --------------------------------------------------------------------------- #
# Group 4: action / tool coverage
# --------------------------------------------------------------------------- #

def _coverage_checks(metrics: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    coverage = metrics.get("coverage") or {}
    severity = cfg["severity"]

    unseen_action = coverage.get("unseen_action_count")
    unseen_tool = coverage.get("unseen_tool_count")
    n_test = coverage.get("n_test_rows")

    def ratio(count: Optional[int]) -> Optional[float]:
        if count is None or not n_test:
            return None
        return float(count) / float(n_test)

    act_ratio = ratio(unseen_action)
    if act_ratio is None:
        checks.append(_make_check(
            "coverage.unseen_action", "未见动作类别比例",
            SKIP, severity["unseen_action"], None, f"≤ {cfg['max_unseen_action_ratio']}",
            "未见动作计数缺失；检查跳过。", "—",
        ))
    else:
        ok = act_ratio <= cfg["max_unseen_action_ratio"]
        checks.append(_make_check(
            "coverage.unseen_action", "未见动作类别比例",
            PASS if ok else WARN, severity["unseen_action"],
            {"unseen_action_count": unseen_action, "ratio": act_ratio, "n_test_rows": n_test},
            f"≤ {cfg['max_unseen_action_ratio']}",
            f"未见动作比例 {act_ratio:.4f}（{unseen_action}/{n_test}）。",
            "未见动作 one-hot 为全零；扩充训练动作覆盖或标注覆盖边界。" if not ok else "—",
        ))

    tool_ratio = ratio(unseen_tool)
    if tool_ratio is None:
        checks.append(_make_check(
            "coverage.unseen_tool", "未见工具类别比例",
            SKIP, severity["unseen_tool"], None, f"≤ {cfg['max_unseen_tool_ratio']}",
            "未见工具计数缺失；检查跳过。", "—",
        ))
    else:
        ok = tool_ratio <= cfg["max_unseen_tool_ratio"]
        checks.append(_make_check(
            "coverage.unseen_tool", "未见工具类别比例",
            PASS if ok else WARN, severity["unseen_tool"],
            {"unseen_tool_count": unseen_tool, "ratio": tool_ratio, "n_test_rows": n_test},
            f"≤ {cfg['max_unseen_tool_ratio']}",
            f"未见工具比例 {tool_ratio:.4f}（{unseen_tool}/{n_test}）。",
            "未见工具 one-hot 为全零；扩充训练工具覆盖或标注覆盖边界。" if not ok else "—",
        ))

    zero_ratio = coverage.get("zero_onehot_ratio")
    if zero_ratio is None:
        checks.append(_make_check(
            "coverage.zero_onehot", "动作 one-hot 全零比例",
            SKIP, severity["zero_onehot"], None, f"≤ {cfg['max_zero_onehot_ratio']}",
            "全零 one-hot 比例缺失；检查跳过。", "—",
        ))
    else:
        ok = zero_ratio <= cfg["max_zero_onehot_ratio"]
        checks.append(_make_check(
            "coverage.zero_onehot", "动作 one-hot 全零比例",
            PASS if ok else WARN, severity["zero_onehot"],
            {"zero_onehot_ratio": zero_ratio}, f"≤ {cfg['max_zero_onehot_ratio']}",
            f"全零 one-hot 比例 {zero_ratio:.4f}。",
            "全零块对应未见类别；确认是否为覆盖边界而非特征构造错误。" if not ok else "—",
        ))
    return checks


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #

def summarize(checks: Sequence[dict[str, Any]]) -> tuple[str, int]:
    statuses = [c["status"] for c in checks]
    if BLOCK in statuses:
        return "BLOCKED", 2
    if FAIL in statuses:
        return "FAIL", 1
    if WARN in statuses or INCONCLUSIVE in statuses:
        return "WARN", 0
    return "PASS", 0


def evaluate_gate(dataset: dict[str, Any],
                  user_config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    cfg = _merge_config(user_config)
    records = dataset.get("records") or []
    metrics = dataset.get("metrics") or {}

    checks: list[dict[str, Any]] = []
    checks += _data_checks(records, metrics, cfg)
    checks += _health_checks(records, cfg)
    checks += _prediction_checks(records, metrics, cfg)
    checks += _coverage_checks(metrics, cfg)

    overall, exit_code = summarize(checks)
    return {
        "overall_status": overall,
        "exit_code": exit_code,
        "checks": checks,
        "meta": dataset.get("meta") or {},
        "config_used": cfg,
        "threshold_note": THRESHOLD_NOTE,
    }
