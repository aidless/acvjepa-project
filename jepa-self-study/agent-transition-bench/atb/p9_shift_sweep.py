"""P9 shift dose-response sweep (synthetic, NumPy-only).

Runs the P9 dynamics-shift protocol at several ``shift`` values with the same
seed set and reports how the TTT gain and the residual OOD gate change with
the dose. ``shift == source_var`` is the in-distribution control; all other
values are dynamics-shift doses. This module does not change P9's protocol;
it only repeats it across shift values and summarizes the trend.

Synthetic toy only; no real Agent data, no real JEPA model, no closed loop.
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
from .reporting import write_reports, fmt

DEFAULT_SHIFTS = (0.0, 0.06, 0.12, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)


def run_sweep(
    shifts: list[float],
    seeds: int,
    seed_base: int,
    dim: int,
    n_actions: int,
    source_envs: int,
    source_n: int,
    source_var: float,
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
    rows: list[dict[str, Any]] = []
    per_seed_rows: list[dict[str, Any]] = []

    for shift in shifts:
        rep = p9.run_p9(
            seeds=seeds, seed_base=seed_base, dim=dim, n_actions=n_actions,
            source_envs=source_envs, source_n=source_n, source_var=source_var,
            shift=shift, trajectories=trajectories, horizon=horizon,
            warmup=warmup, eval_trajectories=eval_trajectories,
            ridge_alpha=ridge_alpha, noise=noise, bootstrap=bootstrap,
            block_size=block_size, rollout_horizon=rollout_horizon,
        )
        agg = rep["aggregate"]
        fz = agg["one_step"]["source_frozen"]["mse"]
        ttt = agg["one_step"]["ttt_online"]["mse"]
        orc = agg["one_step"]["oracle_target"]["mse"]
        diff = agg["one_step"]["ttt_vs_frozen_bootstrap_mse_diff"]
        drop_pct = (fz["mean"] - ttt["mean"]) / fz["mean"] * 100.0
        rows.append({
            "shift": float(shift),
            "is_control": bool(abs(shift - source_var) < 1e-12),
            "frozen_mse": fz,
            "ttt_mse": ttt,
            "oracle_mse": orc,
            "ttt_drop_pct": float(drop_pct),
            "ttt_minus_frozen": diff,
            "n_seeds_ci95_high_below_zero": int(
                agg["one_step"]["n_seeds_bootstrap_ci_below_zero"]
            ),
            "ood_auroc": agg["ood"]["auroc"],
            "ood_source_flag_rate": agg["ood"]["source_flag_rate"],
            "ood_target_flag_rate": agg["ood"]["target_flag_rate"],
            "ood_threshold": agg["ood"]["threshold_p95_source"],
        })
        for s in rep["per_seed"]:
            per_seed_rows.append({
                "shift": float(shift),
                "seed": int(s["seed"]),
                "frozen_mse": s["one_step"]["source_frozen"]["mse"],
                "ttt_mse": s["one_step"]["ttt_online"]["mse"],
                "oracle_mse": s["one_step"]["oracle_target"]["mse"],
                "diff": s["ttt_vs_frozen_bootstrap"]["diff"],
                "ci95_high": s["ttt_vs_frozen_bootstrap"]["ci95_high"],
                "ood_auroc": s["ood"]["auroc"],
                "ood_target_flag_rate": s["ood"]["target_flag_rate"],
            })

    shift_arr = np.asarray([r["shift"] for r in rows], dtype=np.float64)
    drop_arr = np.asarray([r["ttt_drop_pct"] for r in rows], dtype=np.float64)
    auroc_arr = np.asarray([r["ood_auroc"]["mean"] for r in rows], dtype=np.float64)
    trend = {
        "pearson_shift_vs_drop_pct": metrics.pearson(shift_arr, drop_arr),
        "spearman_shift_vs_drop_pct": metrics.spearman(shift_arr, drop_arr),
        "pearson_shift_vs_ood_auroc": metrics.pearson(shift_arr, auroc_arr),
        "spearman_shift_vs_ood_auroc": metrics.spearman(shift_arr, auroc_arr),
    }

    elapsed = time.perf_counter() - started
    return {
        "config": {
            "package_version": __version__,
            "shifts": [float(s) for s in shifts],
            "seeds": seeds,
            "seed_base": seed_base,
            "dim": dim,
            "n_actions": n_actions,
            "source_envs": source_envs,
            "source_n": source_n,
            "source_eval_n": 100,
            "source_var": source_var,
            "trajectories": trajectories,
            "horizon": horizon,
            "warmup": warmup,
            "eval_trajectories": eval_trajectories,
            "ridge_alpha": ridge_alpha,
            "noise": noise,
            "bootstrap": bootstrap,
            "block_size": block_size,
            "rollout_horizon": rollout_horizon,
            "experiment_kind": "synthetic_dynamics_shift_ttt_ood_sweep",
            "closed_loop": False,
            "elapsed_seconds": round(elapsed, 4),
        },
        "rows": rows,
        "per_seed": per_seed_rows,
        "trend": trend,
        "disclaimer": p9.TOY_DISCLAIMER,
    }


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    rows = report["rows"]
    lines = [
        "## P9 动力学偏移剂量扫描：TTT 收益与 OOD 门禁（合成）", "",
        f"- shifts: {', '.join(str(s) for s in cfg['shifts'])}",
        f"- seeds={cfg['seeds']}  seed_base={cfg['seed_base']}  dim={cfg['dim']}  "
        f"n_actions={cfg['n_actions']}  source_var={cfg['source_var']}",
        f"- source: {cfg['source_envs']} envs × {cfg['source_n']} transitions; "
        f"target stream {cfg['trajectories']}×{cfg['horizon']}  warmup={cfg['warmup']}",
        f"- bootstrap={cfg['bootstrap']}  block_size={cfg['block_size']}  "
        f"rollout_horizon={cfg['rollout_horizon']}",
        "",
        "### 剂量—响应表（5 种子均值 ± 标准差）", "",
        "| shift | frozen MSE | TTT MSE | drop % | TTT−frozen | CI95<0 seeds | OOD AUROC | target flag |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        label = f"{r['shift']:g}" + (" (control)" if r["is_control"] else "")
        lines.append(
            f"| {label} | {fmt(r['frozen_mse']['mean'])} ± {fmt(r['frozen_mse']['std'])} | "
            f"{fmt(r['ttt_mse']['mean'])} ± {fmt(r['ttt_mse']['std'])} | "
            f"{fmt(r['ttt_drop_pct'])} | "
            f"{fmt(r['ttt_minus_frozen']['mean'])} ± {fmt(r['ttt_minus_frozen']['std'])} | "
            f"{r['n_seeds_ci95_high_below_zero']}/{cfg['seeds']} | "
            f"{fmt(r['ood_auroc']['mean'])} ± {fmt(r['ood_auroc']['std'])} | "
            f"{fmt(r['ood_target_flag_rate']['mean'])} |"
        )
    lines += ["", "### 趋势", "",
              f"- Pearson(shift, drop%) = {fmt(report['trend']['pearson_shift_vs_drop_pct'])}",
              f"- Spearman(shift, drop%) = {fmt(report['trend']['spearman_shift_vs_drop_pct'])}",
              f"- Pearson(shift, OOD AUROC) = {fmt(report['trend']['pearson_shift_vs_ood_auroc'])}",
              f"- Spearman(shift, OOD AUROC) = {fmt(report['trend']['spearman_shift_vs_ood_auroc'])}",
              "",
              "对照说明：`shift == source_var` 是同分布对照；其余 shift 为动力学偏移剂量。"
              "所有数字为合成玩具实验，不能外推为真实环境结论。",
              ""]
    return "\n".join(lines)


def _parse_shifts(text: str) -> list[float]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("empty shift list")
    return [float(p) for p in parts]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P9 shift dose-response sweep (NumPy only)")
    p.add_argument("--shifts", type=_parse_shifts, default=list(DEFAULT_SHIFTS))
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed-base", type=int, default=42)
    p.add_argument("--dim", type=int, default=8)
    p.add_argument("--actions", type=int, default=5)
    p.add_argument("--source-envs", type=int, default=4)
    p.add_argument("--source-n", type=int, default=150)
    p.add_argument("--source-var", type=float, default=0.12)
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
    report = run_sweep(
        shifts=args.shifts, seeds=args.seeds, seed_base=args.seed_base,
        dim=args.dim, n_actions=args.actions, source_envs=args.source_envs,
        source_n=args.source_n, source_var=args.source_var,
        trajectories=args.trajectories, horizon=args.horizon,
        warmup=args.warmup, eval_trajectories=args.eval_trajectories,
        ridge_alpha=args.ridge_alpha, noise=args.noise,
        bootstrap=args.bootstrap, block_size=args.block_size,
        rollout_horizon=args.rollout_horizon,
    )
    md_body = p9.TOY_DISCLAIMER + "\n\n" + _render_md(report)
    tag = f"n{len(args.shifts)}"
    paths = write_reports(args.out_dir, "p9_shift_sweep", tag, report,
                          md_body, seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "n_shifts": len(args.shifts)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
