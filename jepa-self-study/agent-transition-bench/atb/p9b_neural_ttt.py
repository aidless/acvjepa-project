"""P9b: neural (MLP) transition predictor with test-time training under shift.

Extends the P9 synthetic dynamics-shift protocol with a small NumPy MLP next-
state predictor. The environment, source/target split, stream order and
evaluation rows are identical to P9's generator (same seed -> same stream).
The frozen MLP is trained on source transitions only; online TTT copies the
source weights and performs one prequential gradient step per observed target
transition (predict first, then observe and update). An offline MLP fitted on
all target rows is reported as an in-sample oracle upper bound only.

The head-to-head comparison is paired by construction: Ridge-TTT and MLP-TTT
are evaluated on the same target rows and trajectory groups, and the
difference is tested with a trajectory-group bootstrap.

Honesty boundary: this is a synthetic toy with a small hand-written MLP, not a
real JEPA encoder/world model, not a real Agent stream, and not closed-loop
control. NumPy + standard library only; offline.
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
from . import p9_ttt_shift as p9
from .p5_neural_jepa import _Adam
from .reporting import write_reports, fmt

TOY_DISCLAIMER = (
    "【合成玩具实验】本报告由 atb 包内合成动力学、NumPy 线性 Ridge 与手写小 MLP 生成；"
    "不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，"
    "也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、"
    "有监督/在线适应对照与统计口径。"
)

METHODS = (
    "ridge_frozen",
    "ridge_ttt",
    "ridge_oracle",
    "mlp_frozen",
    "mlp_ttt",
    "mlp_oracle",
)
PAIR_KEYS = (
    "mlp_ttt_minus_ridge_ttt",
    "mlp_ttt_minus_mlp_frozen",
    "ridge_ttt_minus_ridge_frozen",
)


# --------------------------------------------------------------------------- #
# Shared P9 stream (must match p9.run_seed's RNG call order exactly)
# --------------------------------------------------------------------------- #

def build_seed_data(seed: int, cfg: dict[str, Any]) -> dict[str, Any]:
    """Generate the exact same source/target data as ``p9.run_seed``."""
    dim = cfg["dim"]
    n_actions = cfg["n_actions"]
    feature_dim = dim + n_actions + 1
    rng = np.random.default_rng(seed)

    A, B0 = p9.make_env_params(rng, dim, n_actions)

    src_acc = p9.RidgeAccumulator(feature_dim)
    source_X, source_Y = [], []
    source_eval_X, source_eval_Y = [], []
    source_eval_residuals = []
    for _ in range(cfg["source_envs"]):
        B_env = p9.sample_action_effects(rng, B0, cfg["source_var"])
        d_tr = p9.generate_transitions(rng, A, B_env, cfg["source_n"], dim, cfg["noise"])
        X_tr = p9.make_features(d_tr["states"], d_tr["actions"], n_actions)
        src_acc.add(X_tr, d_tr["next_states"])
        source_X.append(X_tr)
        source_Y.append(d_tr["next_states"])

        d_ev = p9.generate_transitions(rng, A, B_env, cfg["source_eval_n"], dim, cfg["noise"])
        X_ev = p9.make_features(d_ev["states"], d_ev["actions"], n_actions)
        source_eval_X.append(X_ev)
        source_eval_Y.append(d_ev["next_states"])
        pred_ev = X_ev @ src_acc.theta(cfg["ridge_alpha"])
        source_eval_residuals.append(p9._row_mse(pred_ev, d_ev["next_states"]))

    source_residuals = np.concatenate(source_eval_residuals)
    theta_src = src_acc.theta(cfg["ridge_alpha"])

    B_target = p9.sample_action_effects(rng, B0, cfg["shift"])
    target_trajs = p9.generate_trajectories(
        rng, A, B_target, cfg["trajectories"], cfg["horizon"], dim, cfg["noise"]
    )
    stream = p9.flatten_trajectories(target_trajs, n_actions)
    X = p9.make_features(stream["states"], stream["actions"], n_actions)
    Y = stream["next_states"]
    groups = stream["groups"]

    eval_trajs = p9.generate_trajectories(
        rng, A, B_target, cfg["eval_trajectories"], cfg["horizon"], dim, cfg["noise"]
    )

    return {
        "A": A,
        "B0": B0,
        "src_acc": src_acc,
        "theta_src": theta_src,
        "source_X": np.concatenate(source_X),
        "source_Y": np.concatenate(source_Y),
        "source_eval_X": np.concatenate(source_eval_X),
        "source_eval_Y": np.concatenate(source_eval_Y),
        "source_train_X_by_env": source_X,
        "source_train_Y_by_env": source_Y,
        "source_eval_X_by_env": source_eval_X,
        "source_eval_Y_by_env": source_eval_Y,
        "n_source_envs": len(source_X),
        "source_residuals": source_residuals,
        "X": X,
        "Y": Y,
        "groups": groups,
        "stream": stream,
        "eval_trajs": eval_trajs,
    }


# --------------------------------------------------------------------------- #
# Tiny MLP (one hidden layer, tanh)
# --------------------------------------------------------------------------- #

def init_mlp(rng: np.random.Generator, in_dim: int, hidden: int, out_dim: int
             ) -> dict[str, np.ndarray]:
    return {
        "W1": rng.normal(0.0, np.sqrt(2.0 / in_dim), (in_dim, hidden)),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0.0, np.sqrt(2.0 / hidden), (hidden, out_dim)),
        "b2": np.zeros(out_dim),
    }


def mlp_forward(params: dict[str, np.ndarray], x: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    h = np.tanh(x @ params["W1"] + params["b1"])
    return h @ params["W2"] + params["b2"], h


def mlp_grads(params: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray
              ) -> tuple[dict[str, np.ndarray], float]:
    pred, h = mlp_forward(params, x)
    batch, out_dim = y.shape
    loss = float(np.mean((pred - y) ** 2))
    d_out = 2.0 * (pred - y) / (batch * out_dim)
    gW2 = h.T @ d_out
    gb2 = d_out.sum(axis=0)
    d_h = d_out @ params["W2"].T
    d_pre = d_h * (1.0 - h * h)
    gW1 = x.T @ d_pre
    gb1 = d_pre.sum(axis=0)
    return {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}, loss


def copy_mlp_params(params: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v.copy() for k, v in params.items()}


def train_mlp_source(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    hidden: int,
    steps: int,
    batch: int,
    lr: float,
    clip: float,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    rng = np.random.default_rng(seed + 5000)
    params = init_mlp(rng, x.shape[1], hidden, y.shape[1])
    opt = _Adam(params, lr=lr, clip=clip)
    n = len(x)
    b = max(1, min(batch, n))
    for _ in range(steps):
        idx = rng.choice(n, size=b, replace=False)
        grads, _ = mlp_grads(params, x[idx], y[idx])
        opt.step(params, grads)
    return params, {"batch": b, "steps": steps, "lr": lr}


def mlp_prequential(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    lr: float,
    clip: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Prequential TTT: predict row i, then update on observed (x_i, y_i)."""
    cur = copy_mlp_params(params)
    opt = _Adam(cur, lr=lr, clip=clip)
    n = len(x)
    pred = np.empty_like(y)
    err = np.empty(n, dtype=np.float64)
    for i in range(n):
        p, _ = mlp_forward(cur, x[i : i + 1])
        pred[i] = p[0]
        err[i] = float(np.mean((p[0] - y[i]) ** 2))
        grads, _ = mlp_grads(cur, x[i : i + 1], y[i : i + 1])
        opt.step(cur, grads)
    return pred, err, cur


def _tail_metrics(pred: np.ndarray, target: np.ndarray, err: np.ndarray,
                  tail: slice) -> dict[str, float]:
    return {
        "mse": float(np.mean(err)),
        "mse_tail": float(np.mean(err[tail])),
        "cosine": metrics.cosine_mean(pred, target),
        "cosine_tail": metrics.cosine_mean(pred[tail], target[tail]),
    }


# --------------------------------------------------------------------------- #
# One seed
# --------------------------------------------------------------------------- #

def run_seed(seed: int, cfg: dict[str, Any]) -> dict[str, Any]:
    data = build_seed_data(seed, cfg)
    X, Y, groups = data["X"], data["Y"], data["groups"]
    n_rows = len(X)
    tail = slice(int(cfg["warmup"]), n_rows)

    # --- Ridge branch (identical arithmetic to p9.run_seed) ---
    theta_src = data["theta_src"]
    pred_rf = X @ theta_src
    err_rf = p9._row_mse(pred_rf, Y)
    oracle_acc = p9.fit_ridge(X, Y, cfg["ridge_alpha"], X.shape[1])
    pred_ro = X @ oracle_acc.theta(cfg["ridge_alpha"])
    err_ro = p9._row_mse(pred_ro, Y)

    ttt_acc = p9.RidgeAccumulator(X.shape[1])
    ttt_acc.copy_from(data["src_acc"])
    pred_rt = np.empty_like(Y)
    err_rt = np.empty(n_rows, dtype=np.float64)
    for i in range(n_rows):
        p = X[i] @ ttt_acc.theta(cfg["ridge_alpha"])
        pred_rt[i] = p
        err_rt[i] = float(np.mean((p - Y[i]) ** 2))
        ttt_acc.add(X[i : i + 1], Y[i : i + 1])

    # --- MLP branch (input = [state, action onehot], no intercept) ---
    x_src = data["source_X"][:, :-1]
    y_src = data["source_Y"]
    params_src, _ = train_mlp_source(
        x_src, y_src, seed, cfg["mlp_hidden"], cfg["mlp_source_steps"],
        cfg["mlp_batch"], cfg["mlp_lr"], cfg["grad_clip"],
    )
    x_mlp = X[:, :-1]
    pred_mf, _ = mlp_forward(params_src, x_mlp)
    err_mf = p9._row_mse(pred_mf, Y)

    pred_mt, err_mt, params_ttt = mlp_prequential(
        params_src, x_mlp, Y, cfg["mlp_ttt_lr"], cfg["grad_clip"]
    )

    # Offline oracle: fresh MLP fitted on the whole target stream (in-sample).
    params_oracle, _ = train_mlp_source(
        x_mlp, Y, seed + 900, cfg["mlp_hidden"], cfg["mlp_oracle_steps"],
        cfg["mlp_batch"], cfg["mlp_lr"], cfg["grad_clip"],
    )
    pred_mo, _ = mlp_forward(params_oracle, x_mlp)
    err_mo = p9._row_mse(pred_mo, Y)

    one_step = {
        "ridge_frozen": _tail_metrics(pred_rf, Y, err_rf, tail),
        "ridge_ttt": _tail_metrics(pred_rt, Y, err_rt, tail),
        "ridge_oracle": _tail_metrics(pred_ro, Y, err_ro, tail),
        "mlp_frozen": _tail_metrics(pred_mf, Y, err_mf, tail),
        "mlp_ttt": _tail_metrics(pred_mt, Y, err_mt, tail),
        "mlp_oracle": _tail_metrics(pred_mo, Y, err_mo, tail),
    }

    boot = cfg["bootstrap"]
    paired = {
        "mlp_ttt_minus_ridge_ttt": metrics.bootstrap_mean_diff(
            err_mt[tail], err_rt[tail], groups[tail], boot, seed + 201),
        "mlp_ttt_minus_mlp_frozen": metrics.bootstrap_mean_diff(
            err_mt[tail], err_mf[tail], groups[tail], boot, seed + 202),
        "ridge_ttt_minus_ridge_frozen": metrics.bootstrap_mean_diff(
            err_rt[tail], err_rf[tail], groups[tail], boot, seed + 203),
    }

    block = int(cfg["block_size"])
    curve_mlp = [float(np.mean(err_mt[i : i + block])) for i in range(0, n_rows, block)]
    curve_ridge = [float(np.mean(err_rt[i : i + block])) for i in range(0, n_rows, block)]

    # --- OOD residual gate for both frozen predictors ---
    src_res_rf = data["source_residuals"]
    pred_src_mlp, _ = mlp_forward(params_src, data["source_eval_X"][:, :-1])
    src_res_mlp = p9._row_mse(pred_src_mlp, data["source_eval_Y"])

    def _ood(src_res: np.ndarray, target_err: np.ndarray) -> dict[str, float]:
        threshold = float(np.percentile(src_res, 95))
        scores = np.concatenate([src_res, target_err])
        labels = np.concatenate([
            np.zeros(len(src_res), dtype=np.int64),
            np.ones(len(target_err), dtype=np.int64),
        ])
        return {
            "auroc": metrics.auc_roc(scores, labels),
            "threshold_p95_source": threshold,
            "source_flag_rate": float(np.mean(src_res > threshold)),
            "target_flag_rate": float(np.mean(target_err > threshold)),
            "source_residual_mean": float(np.mean(src_res)),
            "target_residual_mean": float(np.mean(target_err)),
        }

    ood = {"ridge": _ood(src_res_rf, err_rf), "mlp": _ood(src_res_mlp, err_mf)}

    return {
        "seed": seed,
        "n_source_rows": int(len(data["source_X"])),
        "n_target_rows": int(n_rows),
        "one_step": one_step,
        "paired": paired,
        "adaptation_curve_mlp": curve_mlp,
        "adaptation_curve_ridge": curve_ridge,
        "ood": ood,
    }


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def aggregate_seeds(per_seed: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    one: dict[str, dict[str, dict[str, float]]] = {}
    for method in METHODS:
        one[method] = {}
        for key in ("mse", "mse_tail", "cosine", "cosine_tail"):
            one[method][key] = _mean_std([r["one_step"][method][key] for r in per_seed])
    agg["one_step"] = one

    paired: dict[str, Any] = {}
    for key in PAIR_KEYS:
        paired[key] = {
            "diff": _mean_std([r["paired"][key]["diff"] for r in per_seed]),
            "n_seeds_ci95_high_below_zero": int(
                sum(1 for r in per_seed if r["paired"][key]["ci95_high"] < 0)
            ),
            "n_seeds": len(per_seed),
        }
    agg["paired"] = paired

    lengths = {len(r["adaptation_curve_mlp"]) for r in per_seed}
    if len(lengths) == 1:
        nb = lengths.pop()
        agg["adaptation_curve_mlp"] = {
            "block_size": int(cfg["block_size"]),
            "mean": [float(np.mean([r["adaptation_curve_mlp"][i] for r in per_seed])) for i in range(nb)],
            "std": [float(np.std([r["adaptation_curve_mlp"][i] for r in per_seed])) for i in range(nb)],
        }
        agg["adaptation_curve_ridge"] = {
            "block_size": int(cfg["block_size"]),
            "mean": [float(np.mean([r["adaptation_curve_ridge"][i] for r in per_seed])) for i in range(nb)],
            "std": [float(np.std([r["adaptation_curve_ridge"][i] for r in per_seed])) for i in range(nb)],
        }
    else:
        agg["adaptation_curve_mlp"] = {"block_size": int(cfg["block_size"]), "mean": [], "std": []}
        agg["adaptation_curve_ridge"] = {"block_size": int(cfg["block_size"]), "mean": [], "std": []}

    agg["ood"] = {}
    for family in ("ridge", "mlp"):
        agg["ood"][family] = {
            k: _mean_std([r["ood"][family][k] for r in per_seed])
            for k in ("auroc", "threshold_p95_source", "source_flag_rate",
                      "target_flag_rate", "source_residual_mean", "target_residual_mean")
        }
    agg["counts"] = {
        "n_source_rows": per_seed[0]["n_source_rows"],
        "n_target_rows": per_seed[0]["n_target_rows"],
    }
    return agg


def run_p9b(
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
    mlp_hidden: int,
    mlp_source_steps: int,
    mlp_batch: int,
    mlp_lr: float,
    mlp_ttt_lr: float,
    grad_clip: float,
    mlp_oracle_steps: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    cfg: dict[str, Any] = {
        "dim": dim, "n_actions": n_actions, "source_envs": source_envs,
        "source_n": source_n, "source_eval_n": 100, "source_var": source_var,
        "shift": shift, "trajectories": trajectories, "horizon": horizon,
        "warmup": warmup, "eval_trajectories": eval_trajectories,
        "ridge_alpha": ridge_alpha, "noise": noise, "bootstrap": bootstrap,
        "block_size": block_size, "rollout_horizon": 4,
        "mlp_hidden": mlp_hidden, "mlp_source_steps": mlp_source_steps,
        "mlp_batch": mlp_batch, "mlp_lr": mlp_lr, "mlp_ttt_lr": mlp_ttt_lr,
        "grad_clip": grad_clip, "mlp_oracle_steps": mlp_oracle_steps,
    }
    seeds_list = list(range(seed_base, seed_base + seeds))
    per_seed = [run_seed(s, cfg) for s in seeds_list]
    agg = aggregate_seeds(per_seed, cfg)
    elapsed = time.perf_counter() - started

    if shift == source_var:
        boundary_note = (
            "In-distribution control: shift == source_var. The frozen source "
            "model still has source-pool bias; online TTT adapts to the "
            "individual target environment. P9's Ridge OOD gate showed little "
            "separation in this control; the MLP OOD gate is reported as-is "
            "and may still separate source-eval from target rows."
        )
    else:
        boundary_note = (
            "Dynamics shift: target action effects are drawn with scale `shift` "
            "around the same base effect table. Both Ridge-TTT and MLP-TTT "
            "update prequentially on the target stream (predict, observe, "
            "update). The offline target oracles are in-sample upper bounds, "
            "not deployable."
        )

    return {
        "config": {
            "package_version": __version__,
            "seeds": seeds_list,
            **cfg,
            "experiment_kind": "synthetic_dynamics_shift_neural_ttt_ood",
            "closed_loop": False,
            "semantics": (
                "Offline synthetic transition prediction: Ridge-TTT updates "
                "sufficient statistics online; MLP-TTT performs one Adam "
                "gradient step per observed target transition after predicting "
                "it. No reward, no action selection, no execution. Oracles fit "
                "all target rows in-sample as upper bounds only."
            ),
            "elapsed_seconds": round(elapsed, 4),
        },
        "aggregate": agg,
        "per_seed": per_seed,
        "boundary_note": boundary_note,
        "interpretation": [
            "P9b reuses P9's generator with the same seed and call order, so the target stream and trajectory groups are identical to P9's; Ridge-TTT numbers should match P9 for the same config.",
            "The paired bootstrap tests MLP-TTT minus Ridge-TTT squared-error difference over the post-warmup tail, resampling trajectory groups.",
            "The offline oracle (Ridge or MLP fitted on all target rows) is an in-sample upper bound and not deployable.",
            "The OOD gate compares source-eval residuals to target-stream residuals of each frozen predictor at its p95 source threshold.",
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
        "## P9b 神经预测器（NumPy MLP）的测试时适应与 Ridge-TTT 对照（合成）", "",
        f"- seeds={len(cfg['seeds'])}  seed_base={cfg['seeds'][0]}  dim={cfg['dim']}  n_actions={cfg['n_actions']}",
        f"- source: {cfg['source_envs']} envs × {cfg['source_n']} transitions (source_var={cfg['source_var']})",
        f"- target: shift={cfg['shift']}  stream {cfg['trajectories']}×{cfg['horizon']}  warmup={cfg['warmup']}",
        f"- ridge_alpha={cfg['ridge_alpha']}  noise={cfg['noise']}  bootstrap={cfg['bootstrap']}",
        f"- mlp: hidden={cfg['mlp_hidden']}  source_steps={cfg['mlp_source_steps']}  batch={cfg['mlp_batch']}  "
        f"lr={cfg['mlp_lr']}  ttt_lr={cfg['mlp_ttt_lr']}  clip={cfg['grad_clip']}",
        "",
        "### 一步预测（MSE / cosine，full 与 post-warmup tail）", "",
        "| Method | MSE full | MSE tail | cosine full | cosine tail |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        m = agg["one_step"][method]
        lines.append(
            f"| {method} | {fmt(m['mse']['mean'])} ± {fmt(m['mse']['std'])} | "
            f"{fmt(m['mse_tail']['mean'])} ± {fmt(m['mse_tail']['std'])} | "
            f"{fmt(m['cosine']['mean'])} ± {fmt(m['cosine']['std'])} | "
            f"{fmt(m['cosine_tail']['mean'])} ± {fmt(m['cosine_tail']['std'])} |"
        )
    lines += ["", "说明：表内均为 5 种子均值 ± 标准差；配对比较见下。", "", "### 配对 bootstrap（tail 平方误差差，按轨迹组重采样）", "",
              "| comparison | diff mean | diff std | seeds with CI95 upper < 0 |",
              "|---|---:|---:|---:|"]
    for key in PAIR_KEYS:
        p = agg["paired"][key]
        lines.append(
            f"| {key} | {fmt(p['diff']['mean'])} | {fmt(p['diff']['std'])} | "
            f"{p['n_seeds_ci95_high_below_zero']}/{p['n_seeds']} |"
        )
    lines += ["", "### 适应曲线（预序列 MSE，按 block 均值）", "",
              "| block | MLP mean | MLP std | Ridge mean | Ridge std |",
              "|---:|---:|---:|---:|---:|"]
    cm = agg["adaptation_curve_mlp"]
    cr = agg["adaptation_curve_ridge"]
    for i in range(len(cm["mean"])):
        lines.append(
            f"| {i} | {fmt(cm['mean'][i])} | {fmt(cm['std'][i])} | "
            f"{fmt(cr['mean'][i])} | {fmt(cr['std'][i])} |"
        )
    lines += ["", "### OOD 检测（frozen 残差，p95 source 阈值）", "",
              "| family | AUROC mean | AUROC std | threshold | source flag | target flag |",
              "|---|---:|---:|---:|---:|---:|"]
    for family in ("ridge", "mlp"):
        o = agg["ood"][family]
        lines.append(
            f"| {family} | {fmt(o['auroc']['mean'])} | {fmt(o['auroc']['std'])} | "
            f"{fmt(o['threshold_p95_source']['mean'])} | {fmt(o['source_flag_rate']['mean'])} | "
            f"{fmt(o['target_flag_rate']['mean'])} |"
        )
    lines += ["", "### 边界", "", f"- {report['boundary_note']}", "", "### 解读", ""]
    for note in report["interpretation"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P9b neural TTT under dynamics shift (NumPy only)")
    p.add_argument("--seeds", type=int, default=5)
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
    p.add_argument("--mlp-hidden", type=int, default=32)
    p.add_argument("--mlp-source-steps", type=int, default=400)
    p.add_argument("--mlp-oracle-steps", type=int, default=400)
    p.add_argument("--mlp-batch", type=int, default=64)
    p.add_argument("--mlp-lr", type=float, default=0.02)
    p.add_argument("--mlp-ttt-lr", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_p9b(
        seeds=args.seeds, seed_base=args.seed_base, dim=args.dim,
        n_actions=args.actions, source_envs=args.source_envs,
        source_n=args.source_n, source_var=args.source_var, shift=args.shift,
        trajectories=args.trajectories, horizon=args.horizon,
        warmup=args.warmup, eval_trajectories=args.eval_trajectories,
        ridge_alpha=args.ridge_alpha, noise=args.noise,
        bootstrap=args.bootstrap, block_size=args.block_size,
        mlp_hidden=args.mlp_hidden, mlp_source_steps=args.mlp_source_steps,
        mlp_batch=args.mlp_batch, mlp_lr=args.mlp_lr,
        mlp_ttt_lr=args.mlp_ttt_lr, grad_clip=args.grad_clip,
        mlp_oracle_steps=args.mlp_oracle_steps,
    )
    report["disclaimer"] = TOY_DISCLAIMER
    tag = f"shift{args.shift:g}"
    md_body = TOY_DISCLAIMER + "\n\n" + _render_md(report)
    paths = write_reports(args.out_dir, "p9b_neural_ttt", tag, report,
                          md_body, seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
