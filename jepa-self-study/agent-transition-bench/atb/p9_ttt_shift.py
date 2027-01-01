"""P9: test-time adaptation (TTT) and OOD detection under dynamics shift.

Offline synthetic toy experiment. It extends the P1/P2b action-conditioned
transition setup with *environment-level dynamics shift* and a streaming
test-time adaptation protocol:

* A shared state matrix ``A`` and a base action-effect table ``B0`` generate
  ``s_{t+1} = tanh(A s_t + B_g a_t + eps)``.
* Source environments each draw their own action-effect table
  ``B_g = B0 + N(0, source_var)``. A Ridge predictor on ``[s_t, onehot(a_t), 1]``
  is fit on source transitions only (the frozen "source world model").
* The target environment uses ``B_target = B0 + N(0, shift)``.  With
  ``shift == source_var`` the target is an in-distribution control; larger
  ``shift`` is a deployment-time dynamics shift.
* On a stream of target transitions the frozen predictor is evaluated
  prequentially: predict the next state BEFORE seeing it, then add the
  observed (state, action, next_state) to the sufficient statistics and
  re-solve Ridge (online TTT update, no labels/rewards beyond the observed
  next state itself). Oracle Ridge fitted on the target stream is reported as
  an in-sample upper bound only.
* Multi-step rollout (teacher-forced actions) is evaluated on fresh target
  trajectories before/after adaptation: frozen, adapted-at-end, oracle.
* OOD gate: per-row squared residual of the frozen predictor separates
  held-out source transitions from shifted target transitions (AUROC); the
  95th percentile source residual threshold yields a target flag rate.

This is a *synthetic dynamics-shift smoke test*. It does NOT train a real
I-JEPA/V-JEPA world model, does NOT run an Agent, and does NOT call any
network. NumPy + stdlib only; all randomness takes explicit seeds.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import __version__
from . import metrics
from .reporting import write_reports, fmt

TOY_DISCLAIMER = (
    "【合成玩具实验】本报告由 atb 包内合成动力学与 NumPy 线性转移预测器生成；"
    "不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，"
    "也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、"
    "基线阶梯与统计口径。"
)

METHODS = ("global_mean", "identity", "source_frozen", "ttt_online", "oracle_target")
ROLLOUT_METHODS = ("source_frozen", "ttt_online_final", "oracle_target")


# --------------------------------------------------------------------------- #
# Synthetic environment: action-conditioned dynamics with environment shift
# --------------------------------------------------------------------------- #

def make_env_params(
    rng: np.random.Generator,
    dim: int,
    n_actions: int,
    state_scale: float = 0.30,
    action_scale: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw shared state matrix ``A`` and base action-effect table ``B0``."""
    A = rng.normal(0.0, state_scale, (dim, dim))
    B0 = rng.normal(0.0, action_scale, (n_actions, dim))
    return A, B0


def sample_action_effects(
    rng: np.random.Generator, B0: np.ndarray, scale: float
) -> np.ndarray:
    """Environment's own action-effect table: ``B0 + N(0, scale)``."""
    return B0 + rng.normal(0.0, scale, B0.shape)


def generate_transitions(
    rng: np.random.Generator,
    A: np.ndarray,
    B: np.ndarray,
    n: int,
    dim: int,
    noise: float = 0.05,
) -> dict[str, np.ndarray]:
    """Independent one-step samples: ``s0 ~ N(0,1); s1 = tanh(s0 A^T + B[a] + eps)``."""
    s0 = rng.normal(0.0, 1.0, (n, dim))
    actions = rng.integers(0, B.shape[0], n)
    onehot = np.eye(B.shape[0])[actions]
    s1 = np.tanh(s0 @ A.T + onehot @ B + rng.normal(0.0, noise, (n, dim)))
    return {"states": s0, "actions": actions, "next_states": s1}


def generate_trajectories(
    rng: np.random.Generator,
    A: np.ndarray,
    B: np.ndarray,
    n_traj: int,
    horizon: int,
    dim: int,
    noise: float = 0.05,
) -> list[dict[str, np.ndarray]]:
    """Fresh trajectories of length ``horizon`` with random actions."""
    trajs: list[dict[str, np.ndarray]] = []
    for _ in range(n_traj):
        state = rng.normal(0.0, 1.0, dim)
        states = [state.copy()]
        acts: list[int] = []
        for _ in range(horizon):
            a = int(rng.integers(0, B.shape[0]))
            acts.append(a)
            state = np.tanh(state @ A.T + B[a] + rng.normal(0.0, noise, dim))
            states.append(state.copy())
        trajs.append({"states": np.asarray(states), "actions": np.asarray(acts)})
    return trajs


def flatten_trajectories(
    trajs: list[dict[str, np.ndarray]], n_actions: int
) -> dict[str, np.ndarray]:
    """Stack all transitions of trajectories; keep trajectory-group ids."""
    s_list, a_list, sn_list, g_list = [], [], [], []
    for gi, traj in enumerate(trajs):
        st, ac = traj["states"], traj["actions"]
        s_list.append(st[:-1])
        a_list.append(ac)
        sn_list.append(st[1:])
        g_list.append(np.full(len(ac), gi, dtype=np.int64))
    return {
        "states": np.concatenate(s_list),
        "actions": np.concatenate(a_list),
        "next_states": np.concatenate(sn_list),
        "groups": np.concatenate(g_list),
    }


def make_features(states: np.ndarray, actions: np.ndarray, n_actions: int) -> np.ndarray:
    """Feature map ``[s_t, onehot(a_t), 1]``; actions are integer ids."""
    states = np.atleast_2d(np.asarray(states, dtype=np.float64))
    actions = np.atleast_1d(np.asarray(actions, dtype=np.int64))
    onehot = np.eye(n_actions)[actions]
    return np.concatenate([states, onehot, np.ones((len(states), 1))], axis=1)


# --------------------------------------------------------------------------- #
# Online Ridge accumulator (sufficient statistics; supports incremental TTT)
# --------------------------------------------------------------------------- #

class RidgeAccumulator:
    """Incremental Ridge sufficient statistics for ``X -> Y`` (with intercept)."""

    def __init__(self, feature_dim: int):
        self.feature_dim = feature_dim
        self.xtx = np.zeros((feature_dim, feature_dim), dtype=np.float64)
        self.xty: Optional[np.ndarray] = None
        self.n = 0

    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        y = np.atleast_2d(np.asarray(y, dtype=np.float64))
        if self.xty is None:
            self.xty = np.zeros((self.feature_dim, y.shape[1]), dtype=np.float64)
        self.xtx += x.T @ x
        self.xty += x.T @ y
        self.n += x.shape[0]

    def copy_from(self, other: "RidgeAccumulator") -> None:
        self.xtx = other.xtx.copy()
        self.xty = None if other.xty is None else other.xty.copy()
        self.n = other.n

    def theta(self, alpha: float) -> np.ndarray:
        if self.xty is None:
            raise ValueError("RidgeAccumulator: empty statistics")
        gram = self.xtx + alpha * np.eye(self.feature_dim)
        return np.linalg.solve(gram, self.xty)

    def predict(self, x: np.ndarray, alpha: float) -> np.ndarray:
        return np.atleast_2d(x) @ self.theta(alpha)


def fit_ridge(
    x: np.ndarray, y: np.ndarray, alpha: float, feature_dim: int
) -> RidgeAccumulator:
    acc = RidgeAccumulator(feature_dim)
    acc.add(x, y)
    return acc


# --------------------------------------------------------------------------- #
# Metrics helpers
# --------------------------------------------------------------------------- #

def _row_mse(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.mean((pred - target) ** 2, axis=1)


def _one_step_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    return {
        "mse": metrics.mse(pred, target),
        "cosine": metrics.cosine_mean(pred, target),
    }


def _rollout_error(
    trajs: list[dict[str, np.ndarray]],
    theta: np.ndarray,
    n_actions: int,
    horizon: int,
) -> list[float]:
    """Teacher-forced multi-step rollout error for each h=1..horizon.

    The recorded action sequence is supplied; the state is autoregressive.
    Returns mean squared error of predicted vs true state at each horizon h.
    """
    err_sum = np.zeros(horizon, dtype=np.float64)
    count = np.zeros(horizon, dtype=np.float64)
    for traj in trajs:
        st, ac = traj["states"], traj["actions"]
        max_start = len(ac) - horizon
        for start in range(max_start + 1):
            state = st[start].copy()
            for h in range(horizon):
                phi = make_features(state[None, :], np.array([ac[start + h]]), n_actions)
                state = (phi @ theta)[0]
                err_sum[h] += float(np.mean((state - st[start + h + 1]) ** 2))
                count[h] += 1.0
    return (err_sum / np.maximum(count, 1.0)).tolist()


# --------------------------------------------------------------------------- #
# One seed of the P9 protocol
# --------------------------------------------------------------------------- #

def run_seed(seed: int, cfg: dict[str, Any]) -> dict[str, Any]:
    dim = cfg["dim"]
    n_actions = cfg["n_actions"]
    feature_dim = dim + n_actions + 1
    rng = np.random.default_rng(seed)

    A, B0 = make_env_params(rng, dim, n_actions)

    # ---- source environments (training + held-out source evaluation) ----
    src_acc = RidgeAccumulator(feature_dim)
    source_eval_residuals: list[np.ndarray] = []
    for _ in range(cfg["source_envs"]):
        B_env = sample_action_effects(rng, B0, cfg["source_var"])
        d_tr = generate_transitions(rng, A, B_env, cfg["source_n"], dim, cfg["noise"])
        src_acc.add(
            make_features(d_tr["states"], d_tr["actions"], n_actions),
            d_tr["next_states"],
        )
        d_ev = generate_transitions(rng, A, B_env, cfg["source_eval_n"], dim, cfg["noise"])
        x_ev = make_features(d_ev["states"], d_ev["actions"], n_actions)
        source_eval_residuals.append(_row_mse(x_ev @ src_acc.theta(cfg["ridge_alpha"]), d_ev["next_states"]))
    source_residuals = np.concatenate(source_eval_residuals) if source_eval_residuals else np.zeros(0)
    theta_src = src_acc.theta(cfg["ridge_alpha"])

    # ---- target environment (shifted dynamics) ----
    B_target = sample_action_effects(rng, B0, cfg["shift"])
    target_trajs = generate_trajectories(
        rng, A, B_target, cfg["trajectories"], cfg["horizon"], dim, cfg["noise"]
    )
    stream = flatten_trajectories(target_trajs, n_actions)
    X = make_features(stream["states"], stream["actions"], n_actions)
    Y = stream["next_states"]
    groups = stream["groups"]
    n_rows = len(X)

    # Baselines on the target stream.
    # ``src_acc.xty`` is X^T Y (feature_dim x dim); the intercept feature is the
    # last column (all ones), so its row equals the sum of source targets.
    mean_y = src_acc.xty[-1, :] / max(1, src_acc.n)
    pred_global = np.repeat(mean_y[None, :], n_rows, axis=0)
    pred_identity = stream["states"].copy()

    # Frozen source predictor.
    pred_frozen = X @ theta_src
    frozen_err = _row_mse(pred_frozen, Y)
    frozen_cos = metrics.pair_cosine(pred_frozen, Y)

    # Oracle target ridge: in-sample upper bound only (not deployable).
    oracle_acc = fit_ridge(X, Y, cfg["ridge_alpha"], feature_dim)
    theta_oracle = oracle_acc.theta(cfg["ridge_alpha"])
    pred_oracle = X @ theta_oracle

    # TTT: prequential online update on the target stream.
    ttt_acc = RidgeAccumulator(feature_dim)
    ttt_acc.copy_from(src_acc)
    ttt_err = np.empty(n_rows, dtype=np.float64)
    ttt_pred = np.empty_like(Y)
    for i in range(n_rows):
        theta_i = ttt_acc.theta(cfg["ridge_alpha"])
        pred_i = X[i] @ theta_i
        ttt_pred[i] = pred_i
        ttt_err[i] = float(np.mean((pred_i - Y[i]) ** 2))
        ttt_acc.add(X[i : i + 1], Y[i : i + 1])
    theta_ttt_final = ttt_acc.theta(cfg["ridge_alpha"])

    warmup = int(cfg["warmup"])
    tail = slice(warmup, n_rows)
    ttt_tail_mse = float(np.mean(ttt_err[tail])) if n_rows > warmup else float("nan")
    ttt_tail_cos = metrics.cosine_mean(ttt_pred[tail], Y[tail]) if n_rows > warmup else float("nan")

    # Paired group bootstrap of the TTT-vs-frozen squared-error difference on tail.
    diff_boot = metrics.bootstrap_mean_diff(
        ttt_err[tail], frozen_err[tail], groups[tail],
        cfg["bootstrap"], seed + 101,
    )

    # Adaptation curve: mean prequential MSE per block of ``block_size`` rows.
    block = int(cfg["block_size"])
    curve = [float(np.mean(ttt_err[i : i + block])) for i in range(0, n_rows, block)]

    # Rollout on fresh trajectories from the same target environment.
    eval_trajs = generate_trajectories(
        rng, A, B_target, cfg["eval_trajectories"], cfg["horizon"], dim, cfg["noise"]
    )
    rollout = {
        "source_frozen": _rollout_error(eval_trajs, theta_src, n_actions, cfg["rollout_horizon"]),
        "ttt_online_final": _rollout_error(eval_trajs, theta_ttt_final, n_actions, cfg["rollout_horizon"]),
        "oracle_target": _rollout_error(eval_trajs, theta_oracle, n_actions, cfg["rollout_horizon"]),
    }

    # OOD gate on frozen predictor residuals.
    threshold = float(np.percentile(source_residuals, 95))
    scores = np.concatenate([source_residuals, frozen_err])
    labels = np.concatenate([
        np.zeros(len(source_residuals), dtype=np.int64),
        np.ones(n_rows, dtype=np.int64),
    ])
    ood = {
        "auroc": metrics.auc_roc(scores, labels),
        "threshold_p95_source": threshold,
        "source_flag_rate": float(np.mean(source_residuals > threshold)) if len(source_residuals) else float("nan"),
        "target_flag_rate": float(np.mean(frozen_err > threshold)),
        "source_residual_mean": float(np.mean(source_residuals)) if len(source_residuals) else float("nan"),
        "target_residual_mean": float(np.mean(frozen_err)),
    }

    one_step = {
        "global_mean": _one_step_metrics(pred_global, Y),
        "identity": _one_step_metrics(pred_identity, Y),
        "source_frozen": {
            "mse": float(np.mean(frozen_err)),
            "cosine": metrics.cosine_mean(pred_frozen, Y),
        },
        "ttt_online": {"mse": ttt_tail_mse, "cosine": ttt_tail_cos},
        "oracle_target": _one_step_metrics(pred_oracle, Y),
    }

    return {
        "seed": seed,
        "n_source_rows": int(src_acc.n),
        "n_target_rows": int(n_rows),
        "n_source_eval_rows": int(len(source_residuals)),
        "one_step": one_step,
        "ttt_vs_frozen_bootstrap": diff_boot,
        "adaptation_curve_ttt": curve,
        "rollout": rollout,
        "ood": ood,
    }


# --------------------------------------------------------------------------- #
# Aggregation over seeds
# --------------------------------------------------------------------------- #

def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))], dtype=np.float64)
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def aggregate_seeds(per_seed: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    agg: dict[str, Any] = {}

    # one-step metrics
    one: dict[str, dict[str, dict[str, float]]] = {}
    for method in METHODS:
        one[method] = {}
        for metric_name in ("mse", "cosine"):
            one[method][metric_name] = _mean_std(
                [r["one_step"][method][metric_name] for r in per_seed]
            )
    one["ttt_vs_frozen_bootstrap_mse_diff"] = _mean_std(
        [r["ttt_vs_frozen_bootstrap"]["diff"] for r in per_seed]
    )
    one["n_seeds_bootstrap_ci_below_zero"] = float(
        sum(1 for r in per_seed if r["ttt_vs_frozen_bootstrap"]["ci95_high"] < 0)
    )
    agg["one_step"] = one

    # adaptation curve (block means)
    curve_lengths = {len(r["adaptation_curve_ttt"]) for r in per_seed}
    if len(curve_lengths) == 1:
        n_blocks = curve_lengths.pop()
        agg["adaptation_curve_ttt"] = {
            "block_size": int(cfg["block_size"]),
            "mean": [
                float(np.mean([r["adaptation_curve_ttt"][i] for r in per_seed]))
                for i in range(n_blocks)
            ],
            "std": [
                float(np.std([r["adaptation_curve_ttt"][i] for r in per_seed]))
                for i in range(n_blocks)
            ],
        }
    else:
        agg["adaptation_curve_ttt"] = {"block_size": int(cfg["block_size"]),
                                       "mean": [], "std": []}

    # rollout
    roll: dict[str, dict[str, dict[str, float]]] = {}
    for method in ROLLOUT_METHODS:
        roll[method] = {}
        for h in range(cfg["rollout_horizon"]):
            vals = [r["rollout"][method][h] for r in per_seed]
            roll[method][f"mse_h{h+1}"] = _mean_std(vals)
    agg["rollout"] = roll

    # ood
    agg["ood"] = {
        k: _mean_std([r["ood"][k] for r in per_seed])
        for k in ("auroc", "threshold_p95_source", "source_flag_rate",
                  "target_flag_rate", "source_residual_mean", "target_residual_mean")
    }

    # counts (all seeds share the same sizes; report from first seed)
    agg["counts"] = {
        "n_source_rows": per_seed[0]["n_source_rows"],
        "n_target_rows": per_seed[0]["n_target_rows"],
        "n_source_eval_rows": per_seed[0]["n_source_eval_rows"],
    }
    return agg


def run_p9(
    seeds: int,
    seed_base: int,
    dim: int,
    n_actions: int,
    source_envs: int,
    source_n: int,
    source_var: float,
    shift: float,
    trajectories: int,
    horizon: int,
    warmup: int,
    eval_trajectories: int,
    ridge_alpha: float,
    noise: float,
    bootstrap: int,
    block_size: int,
    rollout_horizon: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    cfg: dict[str, Any] = {
        "dim": dim, "n_actions": n_actions, "source_envs": source_envs,
        "source_n": source_n, "source_eval_n": 100, "source_var": source_var,
        "shift": shift, "trajectories": trajectories, "horizon": horizon,
        "warmup": warmup, "eval_trajectories": eval_trajectories,
        "ridge_alpha": ridge_alpha, "noise": noise, "bootstrap": bootstrap,
        "block_size": block_size, "rollout_horizon": rollout_horizon,
    }
    seeds_list = list(range(seed_base, seed_base + seeds))
    per_seed = [run_seed(s, cfg) for s in seeds_list]
    agg = aggregate_seeds(per_seed, cfg)
    elapsed = time.perf_counter() - started

    if warmup >= trajectories * horizon:
        boundary_note = "warmup >= target stream rows: no TTT tail to evaluate."
    elif shift == source_var:
        boundary_note = (
            "In-distribution control: shift == source_var, so the target "
            "environment is drawn like a source environment. The frozen model "
            "still has source-pool bias; TTT adapts to the individual target "
            "environment, and the OOD gate should show little separation."
        )
    else:
        boundary_note = (
            "Dynamics shift: target action effects are drawn with scale `shift` "
            "around the same base effect table. Frozen source Ridge is biased "
            "on the target; online TTT updates its sufficient statistics with "
            "observed target transitions (prequential: predict, then observe). "
            "The oracle target Ridge is an in-sample upper bound, not deployable."
        )

    return {
        "config": {
            "package_version": __version__,
            "seeds": seeds_list,
            **cfg,
            "experiment_kind": "synthetic_dynamics_shift_ttt_ood",
            "closed_loop": False,
            "semantics": (
                "Offline synthetic transition prediction: online Ridge update "
                "from observed next states (self-supervised TTT, no reward, no "
                "action selection, no execution). Oracle fits all target rows "
                "in-sample as an upper bound only."
            ),
            "elapsed_seconds": round(elapsed, 4),
        },
        "aggregate": agg,
        "per_seed": per_seed,
        "boundary_note": boundary_note,
        "interpretation": [
            "Under dynamics shift, the frozen source predictor's one-step error is large; TTT prequential error decreases toward the oracle upper bound as target transitions accumulate.",
            "The paired group bootstrap tests whether the TTT-minus-frozen squared-error difference over the post-warmup tail is below zero across the resampled trajectories.",
            "Rollout is teacher-forced on recorded actions: adapted prediction error stays low over a few hops; it is not planning or control.",
            "The OOD gate uses frozen-predictor residual: AUROC separates source-eval rows from shifted target rows; the p95 source threshold flags target rows. In the in-distribution control (shift=source_var) AUROC should be near 0.5 and the target flag rate near the source flag rate.",
            "All numbers are synthetic toy results; no statement about real Agent environments or real JEPA models.",
        ],
        "disclaimer": TOY_DISCLAIMER,
    }


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #

def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    agg = report["aggregate"]
    lines = [
        "## P9 动力学偏移下的测试时适应（TTT）与 OOD（合成）", "",
        f"- seeds={len(cfg['seeds'])}  seed_base={cfg['seeds'][0]}  dim={cfg['dim']}  n_actions={cfg['n_actions']}",
        f"- source: {cfg['source_envs']} envs × {cfg['source_n']} transitions (source_var={cfg['source_var']})",
        f"- target: shift={cfg['shift']}  stream {cfg['trajectories']}×{cfg['horizon']}  warmup={cfg['warmup']}",
        f"- ridge_alpha={cfg['ridge_alpha']}  noise={cfg['noise']}  block_size={cfg['block_size']}  bootstrap={cfg['bootstrap']}",
        "",
        "### 一步预测（target 流，tail）", "",
        "| Method | MSE mean | MSE std | cosine mean | cosine std |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        m = agg["one_step"][method]
        lines.append(
            f"| {method} | {fmt(m['mse']['mean'])} | {fmt(m['mse']['std'])} | "
            f"{fmt(m['cosine']['mean'])} | {fmt(m['cosine']['std'])} |"
        )
    lines.append("")
    diff = agg["one_step"]["ttt_vs_frozen_bootstrap_mse_diff"]
    lines += [
        f"- TTT−frozen squared-error diff (paired group bootstrap, tail): "
        f"{fmt(diff['mean'])} ± {fmt(diff['std'])}（<0 表示 TTT 误差更低）",
        f"- bootstrap 95% CI 上界 < 0 的 seed 数：{agg['one_step']['n_seeds_bootstrap_ci_below_zero']}/{len(cfg['seeds'])}",
        "",
        "### 适应曲线（TTT 预序列 MSE，按 block 均值）", "",
        "| block | mean MSE | std |",
        "|---:|---:|---:|",
    ]
    curve = agg["adaptation_curve_ttt"]
    for i, (mu, sd) in enumerate(zip(curve["mean"], curve["std"])):
        lines.append(f"| {i} | {fmt(mu)} | {fmt(sd)} |")
    lines += [
        "",
        "### 多步 rollout（教师强制动作，fresh target 轨迹）", "",
        "| method | h1 | h2 | h3 | h4 |",
        "|---|---:|---:|---:|---:|",
    ]
    H = cfg["rollout_horizon"]
    for method in ROLLOUT_METHODS:
        row = [method]
        for h in range(1, H + 1):
            row.append(fmt(agg["rollout"][method][f"mse_h{h}"]["mean"]))
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "### OOD 检测（frozen 残差）", "",
        "| metric | mean | std |",
        "|---|---:|---:|",
    ]
    for k in ("auroc", "threshold_p95_source", "source_flag_rate",
              "target_flag_rate", "source_residual_mean", "target_residual_mean"):
        lines.append(f"| {k} | {fmt(agg['ood'][k]['mean'])} | {fmt(agg['ood'][k]['std'])} |")
    lines += ["", "### 边界", "", f"- {report['boundary_note']}", "", "### 解读", ""]
    for note in report["interpretation"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P9 dynamics-shift TTT/OOD experiment (NumPy only)")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--seed-base", type=int, default=42)
    p.add_argument("--dim", type=int, default=8)
    p.add_argument("--actions", type=int, default=5)
    p.add_argument("--source-envs", type=int, default=4)
    p.add_argument("--source-n", type=int, default=150)
    p.add_argument("--source-var", type=float, default=0.12)
    p.add_argument("--shift", type=float, default=0.60)
    p.add_argument("--trajectories", type=int, default=40)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--eval-trajectories", type=int, default=20)
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--block-size", type=int, default=25)
    p.add_argument("--rollout-horizon", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_p9(
        seeds=args.seeds, seed_base=args.seed_base, dim=args.dim,
        n_actions=args.actions, source_envs=args.source_envs,
        source_n=args.source_n, source_var=args.source_var, shift=args.shift,
        trajectories=args.trajectories, horizon=args.horizon,
        warmup=args.warmup, eval_trajectories=args.eval_trajectories,
        ridge_alpha=args.ridge_alpha, noise=args.noise,
        bootstrap=args.bootstrap, block_size=args.block_size,
        rollout_horizon=args.rollout_horizon,
    )
    report["disclaimer"] = TOY_DISCLAIMER
    tag = f"shift{args.shift:g}"
    md_body = TOY_DISCLAIMER + "\n\n" + _render_md(report)
    paths = write_reports(args.out_dir, "p9_ttt_shift", tag, report,
                          md_body, seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
