"""P9c: model-aware OOD calibration diagnostic for the P9/P9b shift protocol.

P9b exposed a calibration caveat: at the in-distribution control (shift ==
source_var) the MLP residual gate had AUROC 0.72 and a 24% target flag rate
at the pooled source-eval p95 threshold, while Ridge had AUROC 0.55 and 0.35%.
This module asks whether *leave-one-environment-out* (LOEO) calibration fixes
the false-flag rate.

Two reference distributions are compared for each frozen predictor:

* ``pooled_source_eval``: residuals of the full-source model on held-out rows
  drawn from the *same* source environments it was trained on (the P9b gate);
* ``leave_one_env_out``: for each source environment, fit a separate frozen
  model on the other source environments and score that environment's eval
  rows. This measures error on an unseen source environment and gives a larger,
  more conservative reference distribution for an unseen target environment.

The target stream is always scored by the full-source model. AUROC of
source-eval vs target rows is invariant under monotone residual calibration,
so the diagnostic focuses on thresholds and flag rates (and reports AUROC
unchanged for reference). No real data, no JEPA encoder, no closed loop.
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
from . import p9b_neural_ttt as p9b
from .reporting import write_reports, fmt

MODELS = ("ridge", "mlp")


def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def _loeo_ridge_residuals(data: dict[str, Any], alpha: float,
                          feature_dim: int) -> tuple[np.ndarray, list[float]]:
    x_by_env = data["source_train_X_by_env"]
    y_by_env = data["source_train_Y_by_env"]
    xe_by_env = data["source_eval_X_by_env"]
    ye_by_env = data["source_eval_Y_by_env"]
    n_env = len(x_by_env)
    all_res, means = [], []
    for e in range(n_env):
        acc = p9.RidgeAccumulator(feature_dim)
        for j in range(n_env):
            if j != e:
                acc.add(x_by_env[j], y_by_env[j])
        theta = acc.theta(alpha)
        res = p9._row_mse(xe_by_env[e] @ theta, ye_by_env[e])
        all_res.append(res)
        means.append(float(np.mean(res)))
    return np.concatenate(all_res), means


def _loeo_mlp_residuals(data: dict[str, Any], cfg: dict[str, Any], seed: int
                        ) -> tuple[np.ndarray, list[float]]:
    x_by_env = data["source_train_X_by_env"]
    y_by_env = data["source_train_Y_by_env"]
    xe_by_env = data["source_eval_X_by_env"]
    ye_by_env = data["source_eval_Y_by_env"]
    n_env = len(x_by_env)
    all_res, means = [], []
    for e in range(n_env):
        x_parts, y_parts = [], []
        for j in range(n_env):
            if j != e:
                x_parts.append(x_by_env[j][:, :-1])
                y_parts.append(y_by_env[j])
        x_tr = np.concatenate(x_parts)
        y_tr = np.concatenate(y_parts)
        params, _ = p9b.train_mlp_source(
            x_tr, y_tr, seed + 10000 + 17 * e,
            cfg["mlp_hidden"], cfg["mlp_source_steps"],
            cfg["mlp_batch"], cfg["mlp_lr"], cfg["grad_clip"],
        )
        pred, _ = p9b.mlp_forward(params, xe_by_env[e][:, :-1])
        res = p9._row_mse(pred, ye_by_env[e])
        all_res.append(res)
        means.append(float(np.mean(res)))
    return np.concatenate(all_res), means


def run_seed(seed: int, cfg: dict[str, Any]) -> dict[str, Any]:
    data = p9b.build_seed_data(seed, cfg)
    X, Y = data["X"], data["Y"]
    n_env = data["n_source_envs"]
    feature_dim = cfg["dim"] + cfg["n_actions"] + 1

    # Full-source frozen models (same construction as P9b).
    theta_ridge = data["theta_src"]
    ridge_t = p9._row_mse(X @ theta_ridge, Y)
    ridge_pooled = data["source_residuals"]

    params_mlp, _ = p9b.train_mlp_source(
        data["source_X"][:, :-1], data["source_Y"], seed,
        cfg["mlp_hidden"], cfg["mlp_source_steps"],
        cfg["mlp_batch"], cfg["mlp_lr"], cfg["grad_clip"],
    )
    x_mlp = X[:, :-1]
    mlp_t = p9._row_mse(p9b.mlp_forward(params_mlp, x_mlp)[0], Y)
    mlp_pooled = p9._row_mse(
        p9b.mlp_forward(params_mlp, data["source_eval_X"][:, :-1])[0],
        data["source_eval_Y"],
    )

    ridge_loeo, ridge_loeo_means = _loeo_ridge_residuals(data, cfg["ridge_alpha"], feature_dim)
    mlp_loeo, mlp_loeo_means = _loeo_mlp_residuals(data, cfg, seed)

    out: dict[str, Any] = {
        "seed": seed,
        "n_source_envs": n_env,
        "n_target_rows": int(len(ridge_t)),
        "n_pooled_source_eval_rows": int(len(ridge_pooled)),
        "n_loeo_calibration_rows": int(len(ridge_loeo)),
        "models": {},
    }

    for model, pooled, loeo, target in (
        ("ridge", ridge_pooled, ridge_loeo, ridge_t),
        ("mlp", mlp_pooled, mlp_loeo, mlp_t),
    ):
        th_p = float(np.percentile(pooled, 95))
        th_l = float(np.percentile(loeo, 95))
        scores = np.concatenate([pooled, target])
        labels = np.concatenate([
            np.zeros(len(pooled), dtype=np.int64),
            np.ones(len(target), dtype=np.int64),
        ])
        auroc = metrics.auc_roc(scores, labels)

        out["models"][model] = {
            "auroc_pooled_reference": float(auroc),
            "auroc_loeo_reference": float(auroc),  # monotone calibration preserves AUROC
            "threshold": {
                "pooled_source_eval": th_p,
                "leave_one_env_out": th_l,
                "loeo_over_pooled": float(th_l / th_p) if th_p > 0 else float("nan"),
            },
            "flag_rate": {
                "pooled_source_eval": {
                    "source_eval": float(np.mean(pooled > th_p)),
                    "target": float(np.mean(target > th_p)),
                },
                "leave_one_env_out": {
                    "loeo_source": float(np.mean(loeo > th_l)),
                    "source_eval": float(np.mean(pooled > th_l)),
                    "target": float(np.mean(target > th_l)),
                },
            },
            "residual_mean": {
                "pooled_source_eval": float(np.mean(pooled)),
                "loeo_source": float(np.mean(loeo)),
                "target": float(np.mean(target)),
                "loeo_by_env": ridge_loeo_means if model == "ridge" else mlp_loeo_means,
            },
        }

    return out


def run_p9c(
    seeds: int,
    seed_base: int,
    dim: int,
    n_actions: int,
    source_envs: int,
    source_n: int,
    source_var: float,
    shift: float,
    ridge_alpha: float,
    noise: float,
    trajectories: int,
    horizon: int,
    eval_trajectories: int,
    mlp_hidden: int,
    mlp_source_steps: int,
    mlp_batch: int,
    mlp_lr: float,
    grad_clip: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    cfg: dict[str, Any] = {
        "dim": dim, "n_actions": n_actions, "source_envs": source_envs,
        "source_n": source_n, "source_eval_n": 100, "source_var": source_var,
        "shift": shift, "trajectories": trajectories, "horizon": horizon,
        "eval_trajectories": eval_trajectories, "ridge_alpha": ridge_alpha,
        "noise": noise, "mlp_hidden": mlp_hidden,
        "mlp_source_steps": mlp_source_steps, "mlp_batch": mlp_batch,
        "mlp_lr": mlp_lr, "grad_clip": grad_clip,
    }
    seeds_list = list(range(seed_base, seed_base + seeds))
    per_seed = [run_seed(s, cfg) for s in seeds_list]

    agg: dict[str, Any] = {"models": {}}
    for model in MODELS:
        rows = [r["models"][model] for r in per_seed]
        a = {
            "auroc_pooled_reference": _mean_std([r["auroc_pooled_reference"] for r in rows]),
            "threshold": {
                k: _mean_std([r["threshold"][k] for r in rows])
                for k in ("pooled_source_eval", "leave_one_env_out", "loeo_over_pooled")
            },
            "flag_rate": {
                "pooled_source_eval": {
                    "source_eval": _mean_std([r["flag_rate"]["pooled_source_eval"]["source_eval"] for r in rows]),
                    "target": _mean_std([r["flag_rate"]["pooled_source_eval"]["target"] for r in rows]),
                },
                "leave_one_env_out": {
                    "loeo_source": _mean_std([r["flag_rate"]["leave_one_env_out"]["loeo_source"] for r in rows]),
                    "source_eval": _mean_std([r["flag_rate"]["leave_one_env_out"]["source_eval"] for r in rows]),
                    "target": _mean_std([r["flag_rate"]["leave_one_env_out"]["target"] for r in rows]),
                },
            },
            "residual_mean": {
                "pooled_source_eval": _mean_std([r["residual_mean"]["pooled_source_eval"] for r in rows]),
                "loeo_source": _mean_std([r["residual_mean"]["loeo_source"] for r in rows]),
                "target": _mean_std([r["residual_mean"]["target"] for r in rows]),
            },
        }
        agg["models"][model] = a

    elapsed = time.perf_counter() - started
    return {
        "config": {
            "package_version": __version__,
            "seeds": seeds_list,
            **cfg,
            "experiment_kind": "synthetic_dynamics_shift_ood_calibration",
            "closed_loop": False,
            "elapsed_seconds": round(elapsed, 4),
        },
        "aggregate": agg,
        "per_seed": per_seed,
        "disclaimer": p9b.TOY_DISCLAIMER,
    }


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    agg = report["aggregate"]
    lines = [
        "## P9c OOD 校准诊断：同一环境池 vs 留一环境（合成）", "",
        f"- seeds={len(cfg['seeds'])}  seed_base={cfg['seeds'][0]}  dim={cfg['dim']}  "
        f"n_actions={cfg['n_actions']}  source_var={cfg['source_var']}  shift={cfg['shift']}",
        f"- source: {cfg['source_envs']} envs × {cfg['source_n']} train / 100 eval transitions; "
        f"target stream {cfg['trajectories']}×{cfg['horizon']}",
        f"- mlp: hidden={cfg['mlp_hidden']}  steps={cfg['mlp_source_steps']}  batch={cfg['mlp_batch']}  "
        f"lr={cfg['mlp_lr']}  clip={cfg['grad_clip']}",
        "",
        "### 阈值与标记率（5 种子均值 ± 标准差）", "",
        "| model | AUROC | pooled thr | LOEO thr | LOEO/pooled | target flag pooled | target flag LOEO | source eval flag LOEO |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        a = agg["models"][model]
        lines.append(
            f"| {model} | {fmt(a['auroc_pooled_reference']['mean'])} | "
            f"{fmt(a['threshold']['pooled_source_eval']['mean'])} | "
            f"{fmt(a['threshold']['leave_one_env_out']['mean'])} | "
            f"{fmt(a['threshold']['loeo_over_pooled']['mean'])} | "
            f"{fmt(a['flag_rate']['pooled_source_eval']['target']['mean'])} | "
            f"{fmt(a['flag_rate']['leave_one_env_out']['target']['mean'])} | "
            f"{fmt(a['flag_rate']['leave_one_env_out']['source_eval']['mean'])} |"
        )
    lines += [
        "",
        "### 残差均值", "",
        "| model | pooled source eval | LOEO source | target |",
        "|---|---:|---:|---:|",
    ]
    for model in MODELS:
        a = agg["models"][model]
        lines.append(
            f"| {model} | {fmt(a['residual_mean']['pooled_source_eval']['mean'])} | "
            f"{fmt(a['residual_mean']['loeo_source']['mean'])} | "
            f"{fmt(a['residual_mean']['target']['mean'])} |"
        )
    lines += [
        "",
        "### 解读与边界", "",
        "- AUROC 是秩统计量，对残差的任意单调校准不变；校准只能改变阈值与标记率。",
        "- `pooled_source_eval` 阈值来自完整源模型在已见源环境上的留出行；"
        "`leave_one_env_out` 阈值来自在未见源环境上评估的模型，更接近目标新环境的误差分布。",
        "- 该诊断只衡量残差门禁校准，不改变 P9/P9b 的 TTT 结果；合成玩具，不能外推到真实环境。",
        "",
    ]
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P9c OOD calibration diagnostic (NumPy only)")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed-base", type=int, default=42)
    p.add_argument("--dim", type=int, default=8)
    p.add_argument("--actions", type=int, default=5)
    p.add_argument("--source-envs", type=int, default=4)
    p.add_argument("--source-n", type=int, default=150)
    p.add_argument("--source-var", type=float, default=0.12)
    p.add_argument("--shift", type=float, default=0.12)
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--trajectories", type=int, default=40)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--eval-trajectories", type=int, default=20)
    p.add_argument("--mlp-hidden", type=int, default=32)
    p.add_argument("--mlp-source-steps", type=int, default=400)
    p.add_argument("--mlp-batch", type=int, default=64)
    p.add_argument("--mlp-lr", type=float, default=0.02)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_p9c(
        seeds=args.seeds, seed_base=args.seed_base, dim=args.dim,
        n_actions=args.actions, source_envs=args.source_envs,
        source_n=args.source_n, source_var=args.source_var, shift=args.shift,
        ridge_alpha=args.ridge_alpha, noise=args.noise,
        trajectories=args.trajectories, horizon=args.horizon,
        eval_trajectories=args.eval_trajectories,
        mlp_hidden=args.mlp_hidden, mlp_source_steps=args.mlp_source_steps,
        mlp_batch=args.mlp_batch, mlp_lr=args.mlp_lr, grad_clip=args.grad_clip,
    )
    tag = f"shift{args.shift:g}"
    md_body = p9b.TOY_DISCLAIMER + "\n\n" + _render_md(report)
    paths = write_reports(args.out_dir, "p9c_ood_calibration", tag, report,
                          md_body, seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
