"""P2: trajectory-level multi-step rollout evaluation.

Whole trajectories are kept on one side of the split. Reports:
  - rollout error curve h=1..H (MSE, cosine), showing error accumulation;
  - multi-hop hit@k (mh@5) and path hit rate, separate from single-hop hit@5;
  - correlation between predicted progress score and final task_success
    (Pearson + Spearman; correlation != causation, stated in report).

Synthetic trajectories are generated in-package. Only NumPy + stdlib.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import __version__
from . import data as data_mod
from . import metrics
from . import baselines
from . import synthetic
from .reporting import write_reports, SYNTHETIC_DISCLAIMER, fmt


def _trajectory_arrays(trajs: list[dict[str, object]]) -> dict[str, np.ndarray]:
    states = [np.asarray(step["state"], dtype=np.float64)
              for t in trajs for step in t["steps"]]
    afters = [np.asarray(step["state_after"], dtype=np.float64)
              for t in trajs for step in t["steps"]]
    return {"states": np.stack(states), "afters": np.stack(afters)}


def run_p2(
    n_traj: int, dim: int, horizon: int, seed: int,
    test_ratio: float, ridge_alpha: float, knn_k: int, bootstrap: int,
    trajs_input: Optional[Path] = None,
) -> dict[str, Any]:
    if trajs_input is not None:
        trajs = data_mod.load_trajectory_jsonl(trajs_input)
    else:
        trajs = synthetic.make_trajectories_p2(n_traj, dim, horizon, seed)

    test_mask = data_mod.trajectory_group_split(trajs, test_ratio, seed)
    train_trajs = [t for t, m in zip(trajs, test_mask) if not m]
    test_trajs = [t for t, m in zip(trajs, test_mask) if m]

    if not train_trajs or not test_trajs:
        raise ValueError(
            f"split produced empty side: train={len(train_trajs)} test={len(test_trajs)}; "
            "increase trajectory count or adjust test_ratio"
        )
    train_arr = _trajectory_arrays(train_trajs)
    test_arr = _trajectory_arrays(test_trajs)
    Xtr, Ytr = train_arr["states"], train_arr["afters"]
    Xte, Yte = test_arr["states"], test_arr["afters"]

    # Single-step predictor trained on training transitions.
    ridge_pred = baselines.ridge_fit_predict(Xtr, Ytr, Xte, ridge_alpha)
    knn_pred = baselines.knn_conditional_mean(Xtr, Ytr, Xte, knn_k)
    single = {
        "ridge": {
            "mse": metrics.mse(ridge_pred, Yte),
            "cosine": metrics.cosine_mean(ridge_pred, Yte),
            "hit_at_5": metrics.hit_at_k(ridge_pred, Yte, np.arange(len(Yte)), k=5),
        },
        "knn": {
            "mse": metrics.mse(knn_pred, Yte),
            "cosine": metrics.cosine_mean(knn_pred, Yte),
            "hit_at_5": metrics.hit_at_k(knn_pred, Yte, np.arange(len(Yte)), k=5),
        },
    }

    # Flat index of each test trajectory's step in Yte, for multi-hop retrieval.
    flat_index: list[int] = []
    cursor = 0
    for traj in test_trajs:
        flat_index.extend(range(cursor, cursor + len(traj["steps"])))
        cursor += len(traj["steps"])

    # Multi-step rollout: start from test trajectory initial state, repeatedly
    # apply ridge predictor; compare to recorded state_after at each horizon.
    rollout: list[dict[str, Any]] = []
    flat_pos = 0
    for h in range(1, horizon + 1):
        mse_h, cos_h = [], []
        multi_hits: list[bool] = []
        path_hits: list[bool] = []
        for traj in test_trajs:
            steps = traj["steps"]
            state = np.asarray(steps[0]["state"], dtype=np.float64).copy()
            history: list[np.ndarray] = [state]
            for step_i in range(min(h, len(steps))):
                pred = baselines.ridge_fit_predict(Xtr, Ytr, state[None, :], ridge_alpha)[0]
                state = pred
                history.append(state)
            target = np.asarray(steps[min(h - 1, len(steps) - 1)]["state_after"], dtype=np.float64)
            mse_h.append(float(np.mean((state - target) ** 2)))
            cos_h.append(float(np.sum(metrics.l2_normalize(state[None, :]) *
                                      metrics.l2_normalize(target[None, :]))) )
            # Multi-hop retrieval: predicted state at hop h against all recorded
            # afters in test set; true index = flat index of this step.
            true_idx = flat_index[flat_pos + min(h - 1, len(steps) - 1)]
            multi_hits.append(metrics.hit_at_k(
                state[None, :], Yte, np.array([true_idx]), k=5) >= 0.5)
            # Path hit: every hop's prediction is within top-5 of recorded afters.
            path_ok = True
            for hop, predicted in enumerate(history[1:]):
                tgt = np.asarray(steps[hop]["state_after"], dtype=np.float64)
                c = float(np.sum(metrics.l2_normalize(predicted[None, :]) *
                                 metrics.l2_normalize(tgt[None, :])))
                if c < 0.5:
                    path_ok = False
            path_hits.append(path_ok)
            flat_pos += len(steps)
        flat_pos = 0
        rollout.append({
            "horizon": h,
            "mse": float(np.mean(mse_h)) if mse_h else float("nan"),
            "cosine": float(np.mean(cos_h)) if cos_h else float("nan"),
            "multi_hop_hit_at_5": float(np.mean(multi_hits)) if multi_hits else float("nan"),
            "path_hit_rate": float(np.mean(path_hits)) if path_hits else float("nan"),
        })

    # Progress score vs task_success correlation (test trajectories).
    progress = np.array([t.get("progress_score", 0.0) for t in test_trajs], dtype=np.float64)
    success = np.array([int(t["task_success"]) for t in test_trajs], dtype=np.int64)
    correlation = {
        "pearson": metrics.pearson(progress, success),
        "spearman": metrics.spearman(progress, success),
        "n_test_trajectories": len(test_trajs),
        "note": "Correlation between progress estimate and task success; this does not establish causation.",
    }

    return {
        "config": {
            "package_version": __version__,
            "n_total_trajectories": len(trajs),
            "n_train_trajectories": len(train_trajs),
            "n_test_trajectories": len(test_trajs),
            "dim": dim, "horizon": horizon, "seed": seed,
            "test_ratio": test_ratio, "ridge_alpha": ridge_alpha,
            "knn_k": knn_k, "bootstrap": bootstrap,
        },
        "single_step": single,
        "rollout_curve": rollout,
        "progress_success_correlation": correlation,
        "gate_notes": [
            "Trajectory split keeps whole trajectories on one side; no fragment crosses into training.",
            "Single-step fidelity improvement must not be reported as planning improvement.",
            "Multi-hop hit@k and path hit rate are reported separately from single-hop hit@5.",
        ],
    }


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        "## P2 轨迹级 rollout 评估结果（合成）", "",
        f"- trajectories: total={cfg['n_total_trajectories']} train={cfg['n_train_trajectories']} test={cfg['n_test_trajectories']}",
        f"- dim={cfg['dim']} horizon={cfg['horizon']} seed={cfg['seed']} test_ratio={cfg['test_ratio']}",
        "",
        "### 单步指标", "",
        "| Predictor | MSE | cosine | hit@5 |", "|---|---:|---:|---:|",
    ]
    for predictor, m in report["single_step"].items():
        lines.append(f"| {predictor} | {fmt(m['mse'])} | {fmt(m['cosine'])} | {fmt(m['hit_at_5'])} |")
    lines += ["", "### 多步 rollout 误差曲线", "",
              "| Horizon | MSE | cosine | multi-hop mh@5 | path hit rate |",
              "|---:|---:|---:|---:|---:|"]
    for row in report["rollout_curve"]:
        lines.append(f"| {row['horizon']} | {fmt(row['mse'])} | {fmt(row['cosine'])} | "
                     f"{fmt(row['multi_hop_hit_at_5'])} | {fmt(row['path_hit_rate'])} |")
    corr = report["progress_success_correlation"]
    lines += ["", "### 进展分数与任务成功相关性", "",
              f"- Pearson r: {fmt(corr['pearson'])}",
              f"- Spearman rho: {fmt(corr['spearman'])}",
              f"- n test trajectories: {corr['n_test_trajectories']}",
              f"- Note: {corr['note']}", "",
              "### 门禁提示", ""]
    for note in report["gate_notes"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P2 trajectory rollout evaluation (NumPy only)")
    p.add_argument("--input", type=Path, help="trajectory JSONL (optional; otherwise synthetic)")
    p.add_argument("--n-trajectories", type=int, default=60)
    p.add_argument("--dim", type=int, default=16)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-ratio", type=float, default=0.25)
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    p.add_argument("--knn-k", type=int, default=8)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_p2(args.n_trajectories, args.dim, args.horizon, args.seed,
                    args.test_ratio, args.ridge_alpha, args.knn_k, args.bootstrap,
                    trajs_input=args.input)
    report["disclaimer"] = SYNTHETIC_DISCLAIMER
    tag = f"h{args.horizon}" + ("_file" if args.input else "_synth")
    paths = write_reports(args.out_dir, "p2_rollout", tag, report, _render_md(report), seed=args.seed)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
