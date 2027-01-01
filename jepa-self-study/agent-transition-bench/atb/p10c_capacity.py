"""P10c: representation-capacity diagnostic for the P10 observation gap.

P10 and P10b left one factor untested: representation capacity. P10 showed
readout/predictor TTT helps in latent space but loses in observation space;
P10b showed that even decoding the *true* target embedding gives an
observation MSE above the direct observation MLP-TTT, and that a small MLP
decoder does not lower that floor. P10c changes **only** ``z_dim``
(default 8 -> 16) on the same stream, same seed set, same decoder, and
reports:

* decoder floors (linear and MLP) for both capacities;
* P10 frozen/readout/predictor observation MSE under the linear decoder;
* direct observation MLP-TTT baseline;
* per-seed paired changes (cap16 - cap8) and readout-minus-direct paired
  bootstrap summaries already computed by P10b.

This is the third diagnostic experiment on the same question; P10 and P10b
already ruled out "readout TTT ineffective in latent space" and "decoder
nonlinearity" respectively. Synthetic toy only; no real JEPA encoder, no real
data, no closed loop.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import __version__
from . import p10b_gap_diag as p10b
from .reporting import write_reports, fmt

ARMS = ("cap_small", "cap_large")
ARM_NAMES = {"cap_small": "small z_dim", "cap_large": "large z_dim"}

# metrics extracted from each P10b arm per seed
METRIC_KEYS = (
    "floor_linear_source_eval",
    "floor_linear_target_true",
    "floor_mlp_source_eval",
    "floor_mlp_target_true",
    "obs_frozen_linear",
    "obs_readout_linear",
    "obs_predictor_linear",
    "obs_frozen_mlp_decoder",
    "obs_readout_mlp_decoder",
    "latent_frozen",
    "latent_readout",
    "latent_predictor",
    "direct_obs_frozen",
    "direct_obs_ttt",
)


def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def _extract_arm(rep: dict[str, Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {k: [] for k in METRIC_KEYS}
    out["readout_minus_direct"] = []
    out["readout_minus_direct_ci_high"] = []
    for r in rep["per_seed"]:
        out["floor_linear_source_eval"].append(r["floors"]["linear"]["source_eval_mse"])
        out["floor_linear_target_true"].append(r["floors"]["linear"]["target_true_mse"])
        out["floor_mlp_source_eval"].append(r["floors"]["mlp"]["source_eval_mse"])
        out["floor_mlp_target_true"].append(r["floors"]["mlp"]["target_true_mse"])
        out["obs_frozen_linear"].append(r["p10_obs_tail"]["frozen"]["linear"]["mse_tail"])
        out["obs_readout_linear"].append(r["p10_obs_tail"]["readout_ttt"]["linear"]["mse_tail"])
        out["obs_predictor_linear"].append(r["p10_obs_tail"]["predictor_ttt"]["linear"]["mse_tail"])
        out["obs_frozen_mlp_decoder"].append(r["p10_obs_tail"]["frozen"]["mlp"]["mse_tail"])
        out["obs_readout_mlp_decoder"].append(r["p10_obs_tail"]["readout_ttt"]["mlp"]["mse_tail"])
        out["latent_frozen"].append(r["p10_latent_tail_mse"]["frozen"])
        out["latent_readout"].append(r["p10_latent_tail_mse"]["readout_ttt"])
        out["latent_predictor"].append(r["p10_latent_tail_mse"]["predictor_ttt"])
        out["direct_obs_frozen"].append(r["direct_obs"]["frozen_mse_tail"])
        out["direct_obs_ttt"].append(r["direct_obs"]["ttt_mse_tail"])
        p = r["paired"]["readout_ttt__linear_minus_direct_obs_ttt"]
        out["readout_minus_direct"].append(p["diff"])
        out["readout_minus_direct_ci_high"].append(p["ci95_high"])
    return out


def run_p10c(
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
    o_dim: int,
    obs_noise: float,
    z_dim_small: int,
    z_dim_large: int,
    rep_hidden: int,
    rep_steps: int,
    rep_batch: int,
    rep_lr: float,
    ema_tau: float,
    rep_ttt_lr: float,
    direct_hidden: int,
    direct_steps: int,
    direct_batch: int,
    direct_lr: float,
    direct_ttt_lr: float,
    grad_clip: float,
    decoder_alpha: float,
    dec_hidden: int,
    dec_steps: int,
    dec_batch: int,
    dec_lr: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    common = dict(
        seeds=seeds, seed_base=seed_base, dim=dim, n_actions=n_actions,
        source_envs=source_envs, source_n=source_n, source_var=source_var,
        shift=shift, trajectories=trajectories, horizon=horizon,
        warmup=warmup, eval_trajectories=eval_trajectories,
        ridge_alpha=ridge_alpha, noise=noise, bootstrap=bootstrap,
        o_dim=o_dim, obs_noise=obs_noise, rep_hidden=rep_hidden,
        rep_steps=rep_steps, rep_batch=rep_batch, rep_lr=rep_lr,
        ema_tau=ema_tau, rep_ttt_lr=rep_ttt_lr, direct_hidden=direct_hidden,
        direct_steps=direct_steps, direct_batch=direct_batch,
        direct_lr=direct_lr, direct_ttt_lr=direct_ttt_lr,
        grad_clip=grad_clip, decoder_alpha=decoder_alpha,
        dec_hidden=dec_hidden, dec_steps=dec_steps, dec_batch=dec_batch,
        dec_lr=dec_lr,
    )
    arms_rep = {
        "cap_small": p10b.run_p10b(z_dim=z_dim_small, **common),
        "cap_large": p10b.run_p10b(z_dim=z_dim_large, **common),
    }
    extracted = {arm: _extract_arm(arms_rep[arm]) for arm in ARMS}

    agg_arms: dict[str, Any] = {}
    for arm in ARMS:
        metric_agg = {k: _mean_std(extracted[arm][k]) for k in METRIC_KEYS}
        metric_agg["readout_minus_direct"] = {
            "diff": _mean_std(extracted[arm]["readout_minus_direct"]),
            "n_seeds_ci95_high_below_zero": int(
                sum(1 for h in extracted[arm]["readout_minus_direct_ci_high"] if h < 0)
            ),
            "n_seeds": len(extracted[arm]["readout_minus_direct"]),
        }
        agg_arms[arm] = metric_agg

    paired_metrics: dict[str, Any] = {}
    for k in METRIC_KEYS:
        diffs = [
            float(np.asarray(extracted["cap_large"][k])[i] -
                  np.asarray(extracted["cap_small"][k])[i])
            for i in range(seeds)
        ]
        paired_metrics[k] = {
            "large_minus_small": _mean_std(diffs),
            "n_seeds_large_lower": int(sum(1 for d in diffs if d < 0)),
            "n_seeds": seeds,
        }

    elapsed = time.perf_counter() - started
    return {
        "config": {
            "package_version": __version__,
            "seeds": list(range(seed_base, seed_base + seeds)),
            "seed_base": seed_base, "dim": dim, "n_actions": n_actions,
            "source_envs": source_envs, "source_n": source_n,
            "source_eval_n": 100, "source_var": source_var, "shift": shift,
            "trajectories": trajectories, "horizon": horizon, "warmup": warmup,
            "eval_trajectories": eval_trajectories, "ridge_alpha": ridge_alpha,
            "noise": noise, "bootstrap": bootstrap, "o_dim": o_dim,
            "obs_noise": obs_noise, "z_dim_small": z_dim_small,
            "z_dim_large": z_dim_large, "rep_hidden": rep_hidden,
            "rep_steps": rep_steps, "rep_batch": rep_batch, "rep_lr": rep_lr,
            "ema_tau": ema_tau, "rep_ttt_lr": rep_ttt_lr,
            "direct_hidden": direct_hidden, "direct_steps": direct_steps,
            "direct_batch": direct_batch, "direct_lr": direct_lr,
            "direct_ttt_lr": direct_ttt_lr, "grad_clip": grad_clip,
            "decoder_alpha": decoder_alpha, "dec_hidden": dec_hidden,
            "dec_steps": dec_steps, "dec_batch": dec_batch, "dec_lr": dec_lr,
            "experiment_kind": "synthetic_dynamics_shift_representation_capacity_diagnostic",
            "closed_loop": False,
            "semantics": (
                "Only z_dim changes between the two arms (default 8 vs 16); "
                "stream, seeds, decoders and direct observation baseline are "
                "identical. Floors decode the true target embedding; paired "
                "large-minus-small differences are over the same seeds."
            ),
            "elapsed_seconds": round(elapsed, 4),
        },
        "arms": agg_arms,
        "paired_large_minus_small": paired_metrics,
        "interpretation": [
            "Floors are MSE of decoding the true target embedding E_t(o_{t+1}) to o_{t+1}; a lower floor means the representation retains more observation information.",
            "Only z_dim changes; stream, seed set, decoders and evaluation rows are identical across arms.",
            "If the larger-z floor drops but the P10 readout observation MSE remains above the direct observation MLP-TTT, capacity helps the bottleneck but does not close the gap in this toy.",
            "Result is synthetic toy only; no real JEPA encoder and no real Agent data.",
        ],
        "disclaimer": p10b.p10.TOY_DISCLAIMER,
    }


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    arms = report["arms"]
    small, large = "cap_small", "cap_large"
    lines = [
        "## P10c 表征容量诊断：仅改变 z_dim（合成）", "",
        f"- seeds={len(cfg['seeds'])}  seed_base={cfg['seed_base']}  shift={cfg['shift']}  "
        f"z_dim: {cfg['z_dim_small']} → {cfg['z_dim_large']}  o_dim={cfg['o_dim']}  obs_noise={cfg['obs_noise']}",
        f"- 其他超参不变：rep_hidden={cfg['rep_hidden']} steps={cfg['rep_steps']} batch={cfg['rep_batch']} "
        f"lr={cfg['rep_lr']} ema_tau={cfg['ema_tau']}; decoder linear alpha={cfg['decoder_alpha']}, "
        f"MLP hidden={cfg['dec_hidden']} steps={cfg['dec_steps']}",
        "",
        "### 两臂指标（tail MSE，5 种子均值 ± 标准差）", "",
        "| 指标 | z_dim small | z_dim large | large−small | large 更低的种子 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in METRIC_KEYS:
        s = arms[small][k]
        l = arms[large][k]
        p = report["paired_large_minus_small"][k]
        lines.append(
            f"| {k} | {fmt(s['mean'])} ± {fmt(s['std'])} | {fmt(l['mean'])} ± {fmt(l['std'])} | "
            f"{fmt(p['large_minus_small']['mean'])} | {p['n_seeds_large_lower']}/{p['n_seeds']} |"
        )
    lines += [
        "",
        "### readout TTT − direct obs TTT（同臂配对 bootstrap）", "",
        "| arm | diff mean | diff std | CI95 upper<0 seeds |",
        "|---|---:|---:|---:|",
    ]
    for arm in (small, large):
        r = arms[arm]["readout_minus_direct"]
        lines.append(
            f"| {arm} (z_dim={cfg['z_dim_small'] if arm == small else cfg['z_dim_large']}) | "
            f"{fmt(r['diff']['mean'])} | {fmt(r['diff']['std'])} | "
            f"{r['n_seeds_ci95_high_below_zero']}/{r['n_seeds']} |"
        )
    lines += ["", "### 解读与边界", ""]
    for note in report["interpretation"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P10c representation capacity diagnostic (NumPy only)")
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
    p.add_argument("--o-dim", type=int, default=32)
    p.add_argument("--obs-noise", type=float, default=0.10)
    p.add_argument("--z-dim-small", type=int, default=8)
    p.add_argument("--z-dim-large", type=int, default=16)
    p.add_argument("--rep-hidden", type=int, default=32)
    p.add_argument("--rep-steps", type=int, default=400)
    p.add_argument("--rep-batch", type=int, default=64)
    p.add_argument("--rep-lr", type=float, default=0.005)
    p.add_argument("--ema-tau", type=float, default=0.99)
    p.add_argument("--rep-ttt-lr", type=float, default=0.01)
    p.add_argument("--direct-hidden", type=int, default=32)
    p.add_argument("--direct-steps", type=int, default=400)
    p.add_argument("--direct-batch", type=int, default=64)
    p.add_argument("--direct-lr", type=float, default=0.02)
    p.add_argument("--direct-ttt-lr", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--decoder-alpha", type=float, default=0.01)
    p.add_argument("--dec-hidden", type=int, default=32)
    p.add_argument("--dec-steps", type=int, default=400)
    p.add_argument("--dec-batch", type=int, default=64)
    p.add_argument("--dec-lr", type=float, default=0.02)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_p10c(
        seeds=args.seeds, seed_base=args.seed_base, dim=args.dim,
        n_actions=args.actions, source_envs=args.source_envs,
        source_n=args.source_n, source_var=args.source_var, shift=args.shift,
        trajectories=args.trajectories, horizon=args.horizon,
        warmup=args.warmup, eval_trajectories=args.eval_trajectories,
        ridge_alpha=args.ridge_alpha, noise=args.noise,
        bootstrap=args.bootstrap, o_dim=args.o_dim, obs_noise=args.obs_noise,
        z_dim_small=args.z_dim_small, z_dim_large=args.z_dim_large,
        rep_hidden=args.rep_hidden, rep_steps=args.rep_steps,
        rep_batch=args.rep_batch, rep_lr=args.rep_lr, ema_tau=args.ema_tau,
        rep_ttt_lr=args.rep_ttt_lr, direct_hidden=args.direct_hidden,
        direct_steps=args.direct_steps, direct_batch=args.direct_batch,
        direct_lr=args.direct_lr, direct_ttt_lr=args.direct_ttt_lr,
        grad_clip=args.grad_clip, decoder_alpha=args.decoder_alpha,
        dec_hidden=args.dec_hidden, dec_steps=args.dec_steps,
        dec_batch=args.dec_batch, dec_lr=args.dec_lr,
    )
    tag = f"shift{args.shift:g}_z{args.z_dim_small}to{args.z_dim_large}"
    md_body = p10b.p10.TOY_DISCLAIMER + "\n\n" + _render_md(report)
    paths = write_reports(args.out_dir, "p10c_capacity", tag, report,
                          md_body, seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=8))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
