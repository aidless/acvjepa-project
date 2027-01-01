"""P2b: action-conditioned trajectory rollout (teacher-forced action sequence).

Extension of P2. Builds transition samples ``X=[state, action_feature]``,
``Y=state_after`` from trajectory steps. Action features reuse
``atb.baselines.encode_action_feature`` (name / tool / relation_type one-hot
blocks); the vocabulary is fitted on training trajectories only, so unseen
category values produce an all-zero feature block.

Teacher-forced semantics: the rollout feeds the *recorded real action sequence*
to the action-conditioned Ridge at each step. This predicts dynamics given an
action sequence; it is NOT autonomous planning, NOT control, NOT closed-loop
execution.

Split evaluations:
  - ``random``: whole trajectories kept on one side; all categories appear
    on both sides.
  - ``held_out_action``: one action name absent from training.
  - ``unseen_tool``: one tool name absent from training.

On held-out categories the one-hot block is all-zero; the model cannot recover
the unseen action/tool effect. Degradation of the action-conditioned model
toward the state-only baseline on these splits is an expected boundary and is
reported honestly, not hidden.

Only NumPy + stdlib. Synthetic data only; no real Agent, no JEPA training.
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


# --------------------------------------------------------------------------- #
# Flatten trajectory steps into transition records
# --------------------------------------------------------------------------- #

def _flatten(trajs: list[dict[str, object]]) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    flat = 0
    for traj_idx, traj in enumerate(trajs):
        for step in traj["steps"]:
            state = np.asarray(step["state"], dtype=np.float64)
            after = np.asarray(step["state_after"], dtype=np.float64)
            records.append({
                "state": state,
                "after": after,
                "action": step["action"],
                "action_id": int(step.get("action_id", -1)),
                "tool_id": int(step.get("tool_id", -1)),
                "traj_index": traj_idx,
                "flat_index": flat,
                "trajectory_id": traj["trajectory_id"],
                "group_id": traj.get("group_id", traj["trajectory_id"]),
            })
            flat += 1
    return records


def _arrays(records: list[dict[str, object]]) -> dict[str, np.ndarray | list[dict[str, object]]]:
    states = np.stack([r["state"] for r in records])
    afters = np.stack([r["after"] for r in records])
    actions = [r["action"] for r in records]
    traj_idx = np.array([r["traj_index"] for r in records])
    flat_idx = np.array([r["flat_index"] for r in records])
    return {"states": states, "afters": afters, "actions": actions,
            "traj_idx": traj_idx, "flat_idx": flat_idx}


def _split_records(
    records: list[dict[str, object]], mode: str, test_ratio: float, seed: int,
    held_action_id: int, held_tool_id: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if mode == "random":
        trajs = sorted({r["trajectory_id"] for r in records})
        traj_mask = data_mod.trajectory_group_split(
            [{"trajectory_id": t, "group_id": next(r["group_id"] for r in records
                     if r["trajectory_id"] == t)} for t in trajs],
            test_ratio, seed)
        test_traj = {t for t, m in zip(trajs, traj_mask) if m}
        train = [r for r in records if r["trajectory_id"] not in test_traj]
        test = [r for r in records if r["trajectory_id"] in test_traj]
        return train, test

    if mode == "held_out_action":
        train = [r for r in records if r["action_id"] != held_action_id]
        test = [r for r in records if r["action_id"] == held_action_id]
        return train, test

    if mode == "unseen_tool":
        train = [r for r in records if r["tool_id"] != held_tool_id]
        test = [r for r in records if r["tool_id"] == held_tool_id]
        return train, test

    raise ValueError(f"unknown split mode: {mode!r}")


# --------------------------------------------------------------------------- #
# Single-step evaluation
# --------------------------------------------------------------------------- #

def _single_step(
    train: list[dict[str, object]], test: list[dict[str, object]],
    ridge_alpha: float, knn_k: int, bootstrap: int, seed: int,
) -> dict[str, Any]:
    tr = _arrays(train)
    te = _arrays(test)
    s_tr, y_tr, a_tr = tr["states"], tr["afters"], tr["actions"]
    s_te, y_te, a_te = te["states"], te["afters"], te["actions"]

    # Vocabulary fitted on training actions only; unseen test categories -> zero block.
    feat_tr = baselines.encode_action_feature(a_tr, a_tr)
    feat_te = baselines.encode_action_feature(a_te, a_tr)

    methods: dict[str, np.ndarray] = {
        "global_mean": baselines.global_mean_predict(y_tr, len(s_te)),
        "identity": s_te,
        "state_only_ridge": baselines.ridge_fit_predict(s_tr, y_tr, s_te, ridge_alpha),
        "state_only_knn": baselines.knn_conditional_mean(s_tr, y_tr, s_te, knn_k),
        "action_ridge": baselines.ridge_fit_predict(
            np.concatenate([s_tr, feat_tr], axis=1), y_tr,
            np.concatenate([s_te, feat_te], axis=1), ridge_alpha),
        "action_knn": baselines.knn_conditional_mean(
            np.concatenate([s_tr, feat_tr], axis=1), y_tr,
            np.concatenate([s_te, feat_te], axis=1), knn_k),
    }

    def metrics_block(pred: np.ndarray) -> dict[str, float]:
        return {
            "mse": metrics.mse(pred, y_te),
            "cosine": metrics.cosine_mean(pred, y_te),
            "hit_at_5": metrics.hit_at_k(pred, y_te, np.arange(len(y_te)), k=5),
        }

    results = {name: metrics_block(pred) for name, pred in methods.items()}

    # Paired trajectory bootstrap: action_ridge cosine - state_only_ridge cosine.
    cos_action = metrics.pair_cosine(methods["action_ridge"], y_te)
    cos_state = metrics.pair_cosine(methods["state_only_ridge"], y_te)
    traj_groups = te["traj_idx"]
    boot_traj = metrics.bootstrap_mean_diff(cos_action, cos_state, traj_groups,
                                           bootstrap, seed)
    boot_traj["unit"] = "trajectory"
    boot_traj["note"] = ("Primary bootstrap unit: whole trajectories resampled; "
                         "steps inside a trajectory are correlated.")
    boot_row = metrics.bootstrap_mean_diff(cos_action, cos_state, None, bootstrap, seed + 7)
    boot_row["unit"] = "row_auxiliary"
    boot_row["note"] = "Auxiliary row-level bootstrap; secondary to trajectory resampling."

    # Standardized space: standardize state and target on train; one-hot left as-is.
    sm, ss = baselines.standardize_fit(s_tr)
    ym, ys = baselines.standardize_fit(y_tr)
    s_tr_s = baselines.apply_standardize(s_tr, sm, ss)
    y_tr_s = baselines.apply_standardize(y_tr, ym, ys)
    s_te_s = baselines.apply_standardize(s_te, sm, ss)
    y_te_s = baselines.apply_standardize(y_te, ym, ys)
    methods_std: dict[str, np.ndarray] = {
        "global_mean": baselines.global_mean_predict(y_tr_s, len(s_te_s)),
        "identity": s_te_s,
        "state_only_ridge": baselines.ridge_fit_predict(s_tr_s, y_tr_s, s_te_s, ridge_alpha),
        "state_only_knn": baselines.knn_conditional_mean(s_tr_s, y_tr_s, s_te_s, knn_k),
        "action_ridge": baselines.ridge_fit_predict(
            np.concatenate([s_tr_s, feat_tr], axis=1), y_tr_s,
            np.concatenate([s_te_s, feat_te], axis=1), ridge_alpha),
        "action_knn": baselines.knn_conditional_mean(
            np.concatenate([s_tr_s, feat_tr], axis=1), y_tr_s,
            np.concatenate([s_te_s, feat_te], axis=1), knn_k),
    }
    results_std = {name: metrics_block(pred) for name, pred in methods_std.items()}

    return {
        "raw_space": results,
        "standardized_space": results_std,
        "paired_bootstrap_trajectory": boot_traj,
        "paired_bootstrap_row_auxiliary": boot_row,
        "feature_widths": {
            "state_dim": int(s_tr.shape[1]),
            "action_feature_dim": int(feat_tr.shape[1]),
            "action_feature_blocks": ["name", "tool", "relation_type"],
        },
        "n_train": len(train),
        "n_test": len(test),
    }


# --------------------------------------------------------------------------- #
# Teacher-forced action-conditioned rollout
# --------------------------------------------------------------------------- #

def _rollout(
    train: list[dict[str, object]], test_trajs: list[dict[str, object]],
    feat_tr: np.ndarray, s_tr: np.ndarray, y_tr: np.ndarray,
    ridge_alpha: float, horizon: int,
) -> list[dict[str, Any]]:
    """Rollout uses recorded actions (teacher-forced); state autoregresses.

    The action-conditioned Ridge coefficients are fitted once on train
    transitions ``[state, action_feature] -> state_after``. At each rollout
    step the recorded action is encoded with the train-only vocabulary and
    concatenated with the current (predicted) state.
    """
    train_actions = [r["action"] for r in train]
    coef_input = np.concatenate([s_tr, feat_tr], axis=1)

    # Bank: all recorded test afters, indexed flat.
    te_records = _flatten(test_trajs)
    te = _arrays(te_records)
    bank = te["afters"]

    rollout: list[dict[str, Any]] = []
    for h in range(1, horizon + 1):
        mse_h, cos_h, multi_hits, path_hits = [], [], [], []
        for traj in test_trajs:
            steps = traj["steps"]
            state = np.asarray(steps[0]["state"], dtype=np.float64).copy()
            history: list[np.ndarray] = [state]
            for step_i in range(min(h, len(steps))):
                action_dict = steps[step_i]["action"]
                feat = baselines.encode_action_feature([action_dict], train_actions)[0]
                x_in = np.concatenate([state, feat])[None, :]
                state = _ridge_predict_row(coef_input, y_tr, x_in, ridge_alpha)[0]
                history.append(state)
            target = np.asarray(steps[min(h - 1, len(steps) - 1)]["state_after"], dtype=np.float64)
            mse_h.append(float(np.mean((state - target) ** 2)))
            cos_h.append(float(np.sum(metrics.l2_normalize(state[None, :]) *
                                      metrics.l2_normalize(target[None, :]))))
            target_rec = [r for r in te_records if r["trajectory_id"] == traj["trajectory_id"]][
                min(h - 1, len(steps) - 1)]
            multi_hits.append(metrics.hit_at_k(
                state[None, :], bank, np.array([target_rec["flat_index"]]), k=5) >= 0.5)
            path_ok = True
            for hop, predicted in enumerate(history[1:]):
                tgt = np.asarray(steps[hop]["state_after"], dtype=np.float64)
                c = float(np.sum(metrics.l2_normalize(predicted[None, :]) *
                                 metrics.l2_normalize(tgt[None, :])))
                if c < 0.5:
                    path_ok = False
            path_hits.append(path_ok)
        rollout.append({
            "horizon": h,
            "mse": float(np.mean(mse_h)) if mse_h else float("nan"),
            "cosine": float(np.mean(cos_h)) if cos_h else float("nan"),
            "multi_hop_hit_at_5": float(np.mean(multi_hits)) if multi_hits else float("nan"),
            "path_hit_rate": float(np.mean(path_hits)) if path_hits else float("nan"),
        })
    return rollout


def _ridge_predict_row(x_train: np.ndarray, y_train: np.ndarray,
                       x_test: np.ndarray, alpha: float) -> np.ndarray:
    x_mean, x_std = baselines.standardize_fit(x_train)
    y_mean, y_std = baselines.standardize_fit(y_train)
    xtr = baselines.apply_standardize(x_train, x_mean, x_std)
    ytr = baselines.apply_standardize(y_train, y_mean, y_std)
    xte = baselines.apply_standardize(x_test, x_mean, x_std)
    d = xtr.shape[1]
    gram = xtr.T @ xtr + alpha * np.eye(d)
    coef = np.linalg.solve(gram, xtr.T @ ytr)
    return (xte @ coef) * y_std + y_mean


# --------------------------------------------------------------------------- #
# Per-seed and aggregate
# --------------------------------------------------------------------------- #

def run_seed(seed: int, n_traj: int, dim: int, horizon: int, n_actions: int,
             n_tools: int, mode: str, test_ratio: float, ridge_alpha: float,
             knn_k: int, bootstrap: int) -> dict[str, Any]:
    trajs = synthetic.make_trajectories_p2b(n_traj, dim, horizon, seed,
                                            n_actions, n_tools)
    records = _flatten(trajs)
    held_action_id = n_actions - 1
    held_tool_id = n_tools - 1
    train, test = _split_records(records, mode, test_ratio, seed,
                                 held_action_id, held_tool_id)
    if not train or not test:
        raise ValueError(f"split {mode}: empty train={len(train)} test={len(test)}")

    single = _single_step(train, test, ridge_alpha, knn_k, bootstrap, seed)

    # Rollout needs train arrays + train features; test trajectories grouped.
    tr = _arrays(train)
    feat_tr = baselines.encode_action_feature(tr["actions"], tr["actions"])
    test_traj_ids = sorted({r["trajectory_id"] for r in test})
    test_trajs = [t for t in trajs if t["trajectory_id"] in test_traj_ids]
    rollout = _rollout(train, test_trajs, feat_tr, tr["states"], tr["afters"],
                       ridge_alpha, horizon)

    return {
        "seed": seed,
        "single_step": single,
        "rollout_curve": rollout,
    }


def _aggregate_single(seed_results: list[dict[str, Any]], space: str) -> dict[str, Any]:
    methods = list(seed_results[0]["single_step"][space].keys())
    out: dict[str, Any] = {}
    for method in methods:
        metric_names = list(seed_results[0]["single_step"][space][method].keys())
        out[method] = {}
        for metric in metric_names:
            vals = np.array([r["single_step"][space][method][metric] for r in seed_results],
                            dtype=np.float64)
            vals = vals[~np.isnan(vals)]
            out[method][metric] = {
                "mean": float(np.mean(vals)) if len(vals) else float("nan"),
                "std": float(np.std(vals)) if len(vals) else float("nan"),
            }
    return out


def run_p2b(seeds: int, n_traj: int, dim: int, horizon: int, n_actions: int,
            n_tools: int, mode: str, test_ratio: float, ridge_alpha: float,
            knn_k: int, bootstrap: int, seed_base: int,
            input_path: Optional[Path] = None) -> dict[str, Any]:
    if input_path is not None:
        trajs = data_mod.load_trajectory_jsonl(input_path)
        seed_results = [_run_external(trajs, seed_base, mode, test_ratio,
                                      ridge_alpha, knn_k, bootstrap, n_actions, n_tools)]
        seeds_list = [seed_base]
    else:
        seeds_list = list(range(seed_base, seed_base + seeds))
        seed_results = [run_seed(s, n_traj, dim, horizon, n_actions, n_tools, mode,
                                  test_ratio, ridge_alpha, knn_k, bootstrap)
                         for s in seeds_list]

    agg_raw = _aggregate_single(seed_results, "raw_space")
    agg_std = _aggregate_single(seed_results, "standardized_space")

    # Rollout curve averaged across seeds.
    horizon_n = len(seed_results[0]["rollout_curve"])
    rollout_agg: list[dict[str, Any]] = []
    for h in range(horizon_n):
        row = seed_results[0]["rollout_curve"][h]
        entry: dict[str, Any] = {"horizon": row["horizon"]}
        for metric in ("mse", "cosine", "multi_hop_hit_at_5", "path_hit_rate"):
            vals = np.array([r["rollout_curve"][h][metric] for r in seed_results],
                            dtype=np.float64)
            vals = vals[~np.isnan(vals)]
            entry[metric] = {
                "mean": float(np.mean(vals)) if len(vals) else float("nan"),
                "std": float(np.std(vals)) if len(vals) else float("nan"),
            }
        rollout_agg.append(entry)

    # Paired bootstrap reported from the first seed (trajectory-level primary).
    boot = seed_results[0]["single_step"]["paired_bootstrap_trajectory"]
    boot_row = seed_results[0]["single_step"]["paired_bootstrap_row_auxiliary"]
    feat_widths = seed_results[0]["single_step"]["feature_widths"]

    boundary_note = ""
    if mode == "held_out_action":
        boundary_note = (
            "Held-out action: its name one-hot block is all-zero at test time. "
            "The action-conditioned model cannot invent the unseen action effect; "
            "its performance falling back toward the state-only baseline is an "
            "expected coverage boundary, reported here without masking.")
    elif mode == "unseen_tool":
        boundary_note = (
            "Unseen tool: its tool one-hot block is all-zero at test time. "
            "The action-conditioned model cannot recover the unseen tool effect; "
            "degradation toward state-only behavior on this split is an expected "
            "boundary, not a hidden defect.")

    return {
        "config": {
            "package_version": __version__,
            "mode": mode,
            "seeds": seeds_list,
            "n_trajectories": n_traj if input_path is None else len(trajs),
            "dim": dim, "horizon": horizon,
            "n_actions": n_actions, "n_tools": n_tools,
            "test_ratio": test_ratio, "ridge_alpha": ridge_alpha,
            "knn_k": knn_k, "bootstrap": bootstrap,
            "teacher_forced": True,
            "closed_loop": False,
            "rollout_semantics": ("Dynamics prediction conditioned on the recorded "
                                  "action sequence; not autonomous planning, not "
                                  "control, not closed-loop execution."),
        },
        "aggregate": {
            "single_step_raw": agg_raw,
            "single_step_standardized": agg_std,
            "rollout_curve": rollout_agg,
            "paired_bootstrap_trajectory": boot,
            "paired_bootstrap_row_auxiliary": boot_row,
            "feature_widths": feat_widths,
        },
        "per_seed": seed_results,
        "boundary_note": boundary_note,
        "interpretation": [
            "Synthetic trajectories carry a persistent state component plus an identifiable action transition vector.",
            "On the random split the action-conditioned Ridge should beat the state-only Ridge; paired trajectory bootstrap CI supports or rejects the gain.",
            "One-hot encoders have no mechanism to generalize to unseen action/tool categories; held-out splits expose this coverage boundary.",
            "Teacher-forced rollout conditions on recorded actions; it does not select actions or execute a closed loop.",
        ],
    }


def _run_external(trajs, seed, mode, test_ratio, ridge_alpha, knn_k, bootstrap,
                  n_actions, n_tools) -> dict[str, Any]:
    records = _flatten(trajs)
    held_action_id = n_actions - 1
    held_tool_id = n_tools - 1
    train, test = _split_records(records, mode, test_ratio, seed,
                                 held_action_id, held_tool_id)
    single = _single_step(train, test, ridge_alpha, knn_k, bootstrap, seed)
    tr = _arrays(train)
    feat_tr = baselines.encode_action_feature(tr["actions"], tr["actions"])
    test_ids = sorted({r["trajectory_id"] for r in test})
    test_trajs = [t for t in trajs if t["trajectory_id"] in test_ids]
    rollout = _rollout(train, test_trajs, feat_tr, tr["states"], tr["afters"],
                       ridge_alpha, len(trajs[0]["steps"]))
    return {"seed": seed, "single_step": single, "rollout_curve": rollout}


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    agg = report["aggregate"]
    lines = [
        "## P2b 动作条件轨迹 rollout 结果（合成）", "",
        f"- mode=`{cfg['mode']}`  seeds={cfg['seeds']}  n_trajectories={cfg['n_trajectories']}",
        f"- dim={cfg['dim']} horizon={cfg['horizon']} actions={cfg['n_actions']} tools={cfg['n_tools']}",
        f"- teacher_forced={cfg['teacher_forced']}  closed_loop={cfg['closed_loop']}",
        f"- Rollout 语义：{cfg['rollout_semantics']}",
        f"- 特征宽度：state={agg['feature_widths']['state_dim']}, "
        f"action_feature={agg['feature_widths']['action_feature_dim']} "
        f"(blocks: {', '.join(agg['feature_widths']['action_feature_blocks'])})",
        "",
        "### 单步指标（原始空间，跨 seed mean/std）", "",
        "| Method | MSE mean | MSE std | cosine mean | cosine std | hit@5 mean | hit@5 std |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, md in agg["single_step_raw"].items():
        row = [method]
        for metric in ("mse", "cosine", "hit_at_5"):
            row.append(fmt(md[metric]["mean"]))
            row.append(fmt(md[metric]["std"]))
        lines.append("| " + " | ".join(row) + " |")

    boot = agg["paired_bootstrap_trajectory"]
    lines += [
        "",
        "### 配对 bootstrap：action_ridge − state_only_ridge（cosine）", "",
        f"- Unit: **{boot['unit']}**（主口径：整轨迹重采样；步骤在轨迹内相关）",
        f"- diff = {fmt(boot['diff'])}  CI95 = [{fmt(boot['ci95_low'])}, {fmt(boot['ci95_high'])}]",
        f"- Auxiliary row-level: unit={agg['paired_bootstrap_row_auxiliary']['unit']}, "
        f"diff={fmt(agg['paired_bootstrap_row_auxiliary']['diff'])}, "
        f"CI=[{fmt(agg['paired_bootstrap_row_auxiliary']['ci95_low'])}, "
        f"{fmt(agg['paired_bootstrap_row_auxiliary']['ci95_high'])}]",
        "",
        "### Teacher-forced rollout 曲线（跨 seed mean/std）", "",
        "| Horizon | MSE mean | MSE std | cosine mean | mh@5 mean | path hit mean |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in agg["rollout_curve"]:
        lines.append(
            f"| {row['horizon']} | {fmt(row['mse']['mean'])} | {fmt(row['mse']['std'])} | "
            f"{fmt(row['cosine']['mean'])} | {fmt(row['multi_hop_hit_at_5']['mean'])} | "
            f"{fmt(row['path_hit_rate']['mean'])} |")
    if report["boundary_note"]:
        lines += ["", "### 未见类别边界", "", f"- {report['boundary_note']}"]
    lines += ["", "### 解读", ""]
    for note in report["interpretation"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P2b action-conditioned trajectory rollout (NumPy only)")
    p.add_argument("--input", type=Path, help="trajectory JSONL (optional; otherwise synthetic)")
    p.add_argument("--mode", choices=["random", "held_out_action", "unseen_tool"], default="random")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--n-trajectories", type=int, default=120)
    p.add_argument("--dim", type=int, default=16)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--actions", type=int, default=4)
    p.add_argument("--tools", type=int, default=4)
    p.add_argument("--seed-base", type=int, default=42)
    p.add_argument("--test-ratio", type=float, default=0.25)
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    p.add_argument("--knn-k", type=int, default=8)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_p2b(
        seeds=args.seeds, n_traj=args.n_trajectories, dim=args.dim,
        horizon=args.horizon, n_actions=args.actions, n_tools=args.tools,
        mode=args.mode, test_ratio=args.test_ratio, ridge_alpha=args.ridge_alpha,
        knn_k=args.knn_k, bootstrap=args.bootstrap, seed_base=args.seed_base,
        input_path=args.input,
    )
    report["disclaimer"] = SYNTHETIC_DISCLAIMER
    tag = args.mode + ("_file" if args.input else "_synth")
    paths = write_reports(args.out_dir, "p2b_action_rollout", tag, report,
                          _render_md(report), seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
