"""P10b: diagnose the P10 observation-space gap with decoder-floor controls.

P10 decoded latent predictions to observations with a source-only *linear*
ridge decoder and compared with a direct observation MLP-TTT. This module asks
whether the observation-space gap is dominated by the decoder (the latent
representation is fine but the linear decoder is weak) or by the latent
predictor itself.

Two decoders are fit on source rows only:

* ``linear``: ridge map ``[z, 1] -> observation`` (same as P10);
* ``mlp``: small NumPy MLP map ``z -> observation``.

For each decoder we report:

* the **floor**: MSE when decoding the *true* target embedding
  ``E_t(o_{t+1})`` to the observed ``o_{t+1}``. No latent predictor can beat
  this floor with that decoder on those rows.
* P10 frozen / readout-TTT / predictor-TTT observation MSE decoded with that
  decoder, against the direct observation MLP-TTT baseline on the same rows.

All synthetic toy; no real JEPA encoder, no real trajectory data, no closed
loop. NumPy + standard library only.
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
from . import p10_rep_ttt as p10
from . import p5_neural_jepa as p5
from . import p9_ttt_shift as p9
from . import p9b_neural_ttt as p9b
from .reporting import write_reports, fmt

DECODERS = ("linear", "mlp")
LATENT_ARMS = ("frozen", "readout_ttt", "predictor_ttt")
PAIR_KEYS = (
    "readout_ttt__linear_minus_direct_obs_ttt",
    "readout_ttt__mlp_minus_direct_obs_ttt",
    "predictor_ttt__mlp_minus_direct_obs_ttt",
    "readout_ttt__mlp_minus_linear",
    "frozen__mlp_minus_linear",
)


def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def _tail_mse(pred: np.ndarray, target: np.ndarray, tail: slice) -> float:
    return float(np.mean(p9._row_mse(pred[tail], target[tail])))


def _tail_cosine(pred: np.ndarray, target: np.ndarray, tail: slice) -> float:
    return float(metrics.cosine_mean(pred[tail], target[tail]))


def _decode(kind: str, theta_lin: np.ndarray, dec_params: dict[str, np.ndarray],
            z: np.ndarray) -> np.ndarray:
    if kind == "linear":
        return p10.decode(theta_lin, z)
    return p9b.mlp_forward(dec_params, z)[0]


def run_seed(seed: int, cfg: dict[str, Any]) -> dict[str, Any]:
    data = p10.build_observations(seed, cfg)
    o0_tr, o1_tr, a_tr = data["source_train_o0"], data["source_train_o1"], data["source_train_a"]
    o0_ev, o1_ev = data["source_eval_o0"], data["source_eval_o1"]
    o0_t, o1_t, a_t = data["target_o0"], data["target_o1"], data["target_a"]
    groups = data["groups"]
    tail = slice(int(cfg["warmup"]), len(o1_t))

    # Representation trained exactly as in P10 (same seed / hyperparameters).
    rep = p10.train_representation(
        o0_tr, o1_tr, a_tr, seed, cfg["o_dim"], cfg["z_dim"], cfg["n_actions"],
        cfg["rep_hidden"], cfg["rep_steps"], cfg["rep_batch"], cfg["rep_lr"],
        cfg["ema_tau"], cfg["grad_clip"],
    )
    params, target_enc = rep["params"], rep["target"]
    _, z1t_tr = p5._encoder(o1_tr, target_enc)
    _, z1t_ev = p5._encoder(o1_ev, target_enc)
    _, z1t_t = p5._encoder(o1_t, target_enc)

    theta_lin = p10.fit_ridge_decoder(z1t_tr, o1_tr, cfg["decoder_alpha"])
    dec_params, _ = p9b.train_mlp_source(
        z1t_tr, o1_tr, seed + 11000, cfg["dec_hidden"], cfg["dec_steps"],
        cfg["dec_batch"], cfg["dec_lr"], cfg["grad_clip"],
    )

    floors = {}
    for kind in DECODERS:
        floors[kind] = {
            "source_eval_mse": float(
                np.mean((_decode(kind, theta_lin, dec_params, z1t_ev) - o1_ev) ** 2)
            ),
            "target_true_mse": float(
                np.mean((_decode(kind, theta_lin, dec_params, z1t_t) - o1_t) ** 2)
            ),
        }

    # P10 latent predictions (same construction as P10 run).
    _, z0_t = p5._encoder(o0_t, params)
    x_t = np.concatenate([z0_t, a_t], axis=1)
    pred_frozen = p5._predictor(x_t, params)[2]
    pred_readout, err_lat_readout, _, _ = p10.prequential_readout_ttt(
        params, target_enc, o0_t, o1_t, a_t, cfg["rep_ttt_lr"], cfg["grad_clip"]
    )
    pred_predictor, err_lat_predictor = p10.prequential_predictor_ttt(
        params, target_enc, o0_t, o1_t, a_t, cfg["rep_ttt_lr"], cfg["grad_clip"]
    )
    preds = {
        "frozen": pred_frozen,
        "readout_ttt": pred_readout,
        "predictor_ttt": pred_predictor,
    }

    latent_tail = {
        "frozen": _tail_mse(pred_frozen, z1t_t, tail),
        "readout_ttt": _tail_mse(pred_readout, z1t_t, tail),
        "predictor_ttt": _tail_mse(pred_predictor, z1t_t, tail),
    }

    obs_tail: dict[str, dict[str, dict[str, float]]] = {}
    obs_err: dict[str, dict[str, np.ndarray]] = {}
    for arm in LATENT_ARMS:
        obs_tail[arm] = {}
        obs_err[arm] = {}
        for kind in DECODERS:
            decoded = _decode(kind, theta_lin, dec_params, preds[arm])
            err = p9._row_mse(decoded, o1_t)
            obs_err[arm][kind] = err
            obs_tail[arm][kind] = {
                "mse_tail": _tail_mse(decoded, o1_t, tail),
                "cosine_tail": _tail_cosine(decoded, o1_t, tail),
            }

    # Direct observation MLP baseline, exactly as in P10.
    x_obs_tr = np.concatenate([o0_tr, a_tr], axis=1)
    direct_params, _ = p9b.train_mlp_source(
        x_obs_tr, o1_tr, seed + 7000, cfg["direct_hidden"],
        cfg["direct_steps"], cfg["direct_batch"], cfg["direct_lr"],
        cfg["grad_clip"],
    )
    x_obs_t = np.concatenate([o0_t, a_t], axis=1)
    pred_direct_frozen, _ = p9b.mlp_forward(direct_params, x_obs_t)
    pred_direct_ttt, err_direct_ttt, _ = p9b.mlp_prequential(
        direct_params, x_obs_t, o1_t, cfg["direct_ttt_lr"], cfg["grad_clip"]
    )
    direct_err_frozen = p9._row_mse(pred_direct_frozen, o1_t)
    direct_obs = {
        "frozen_mse_tail": _tail_mse(pred_direct_frozen, o1_t, tail),
        "ttt_mse_tail": _tail_mse(pred_direct_ttt, o1_t, tail),
        "frozen_cosine_tail": _tail_cosine(pred_direct_frozen, o1_t, tail),
        "ttt_cosine_tail": _tail_cosine(pred_direct_ttt, o1_t, tail),
    }

    boot = int(cfg["bootstrap"])
    paired = {
        "readout_ttt__linear_minus_direct_obs_ttt": metrics.bootstrap_mean_diff(
            obs_err["readout_ttt"]["linear"][tail], err_direct_ttt[tail],
            groups[tail], boot, seed + 401),
        "readout_ttt__mlp_minus_direct_obs_ttt": metrics.bootstrap_mean_diff(
            obs_err["readout_ttt"]["mlp"][tail], err_direct_ttt[tail],
            groups[tail], boot, seed + 402),
        "predictor_ttt__mlp_minus_direct_obs_ttt": metrics.bootstrap_mean_diff(
            obs_err["predictor_ttt"]["mlp"][tail], err_direct_ttt[tail],
            groups[tail], boot, seed + 403),
        "readout_ttt__mlp_minus_linear": metrics.bootstrap_mean_diff(
            obs_err["readout_ttt"]["mlp"][tail], obs_err["readout_ttt"]["linear"][tail],
            groups[tail], boot, seed + 404),
        "frozen__mlp_minus_linear": metrics.bootstrap_mean_diff(
            obs_err["frozen"]["mlp"][tail], obs_err["frozen"]["linear"][tail],
            groups[tail], boot, seed + 405),
    }

    return {
        "seed": seed,
        "n_source_rows": int(len(o0_tr)),
        "n_target_rows": int(len(o0_t)),
        "floors": floors,
        "p10_latent_tail_mse": latent_tail,
        "p10_obs_tail": obs_tail,
        "direct_obs": direct_obs,
        "paired": paired,
    }


def aggregate_seeds(per_seed: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    agg: dict[str, Any] = {
        "floors": {}, "p10_latent_tail_mse": {}, "p10_obs_tail": {},
        "direct_obs": {}, "paired": {},
    }
    for kind in DECODERS:
        agg["floors"][kind] = {
            k: _mean_std([r["floors"][kind][k] for r in per_seed])
            for k in ("source_eval_mse", "target_true_mse")
        }
    for arm in LATENT_ARMS:
        agg["p10_latent_tail_mse"][arm] = _mean_std(
            [r["p10_latent_tail_mse"][arm] for r in per_seed]
        )
        agg["p10_obs_tail"][arm] = {}
        for kind in DECODERS:
            agg["p10_obs_tail"][arm][kind] = {
                k: _mean_std([r["p10_obs_tail"][arm][kind][k] for r in per_seed])
                for k in ("mse_tail", "cosine_tail")
            }
    for key in ("frozen_mse_tail", "ttt_mse_tail", "frozen_cosine_tail", "ttt_cosine_tail"):
        agg["direct_obs"][key] = _mean_std([r["direct_obs"][key] for r in per_seed])
    for key in PAIR_KEYS:
        agg["paired"][key] = {
            "diff": _mean_std([r["paired"][key]["diff"] for r in per_seed]),
            "n_seeds_ci95_high_below_zero": int(
                sum(1 for r in per_seed if r["paired"][key]["ci95_high"] < 0)
            ),
            "n_seeds": len(per_seed),
        }
    agg["counts"] = {
        "n_source_rows": per_seed[0]["n_source_rows"],
        "n_target_rows": per_seed[0]["n_target_rows"],
    }
    return agg


def run_p10b(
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
    z_dim: int,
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
    cfg: dict[str, Any] = {
        "dim": dim, "n_actions": n_actions, "source_envs": source_envs,
        "source_n": source_n, "source_eval_n": 100, "source_var": source_var,
        "shift": shift, "trajectories": trajectories, "horizon": horizon,
        "warmup": warmup, "eval_trajectories": eval_trajectories,
        "ridge_alpha": ridge_alpha, "noise": noise, "bootstrap": bootstrap,
        "o_dim": o_dim, "obs_noise": obs_noise, "z_dim": z_dim,
        "rep_hidden": rep_hidden, "rep_steps": rep_steps, "rep_batch": rep_batch,
        "rep_lr": rep_lr, "ema_tau": ema_tau, "rep_ttt_lr": rep_ttt_lr,
        "direct_hidden": direct_hidden, "direct_steps": direct_steps,
        "direct_batch": direct_batch, "direct_lr": direct_lr,
        "direct_ttt_lr": direct_ttt_lr, "grad_clip": grad_clip,
        "decoder_alpha": decoder_alpha, "dec_hidden": dec_hidden,
        "dec_steps": dec_steps, "dec_batch": dec_batch, "dec_lr": dec_lr,
    }
    seeds_list = list(range(seed_base, seed_base + seeds))
    per_seed = [run_seed(s, cfg) for s in seeds_list]
    agg = aggregate_seeds(per_seed, cfg)
    elapsed = time.perf_counter() - started

    return {
        "config": {
            "package_version": __version__,
            "seeds": seeds_list,
            **cfg,
            "experiment_kind": "synthetic_dynamics_shift_representation_gap_diagnostics",
            "closed_loop": False,
            "semantics": (
                "Offline synthetic gap diagnostics on the P10 observation stream. "
                "Decoder floors decode the true target embedding; they are lower "
                "bounds for any latent predictor using that decoder. P10 arms and "
                "the direct observation MLP are scored on the same target rows."
            ),
            "elapsed_seconds": round(elapsed, 4),
        },
        "aggregate": agg,
        "per_seed": per_seed,
        "interpretation": [
            "Decoder floor = MSE of decoding the true target embedding E_t(o_{t+1}) to the observed o_{t+1}; no latent predictor can do better than that floor with the same decoder on those rows.",
            "If the linear-decoder floor exceeds the direct observation MLP-TTT error, the linear decoder alone makes the P10 observation-space comparison hard; a nonlinear decoder is tested as the other arm.",
            "If the nonlinear-decoder floor falls below the direct baseline but P10 decoded predictions still exceed it, the remaining gap is latent prediction/readout capacity, not the decoder.",
            "All numbers are synthetic toy results; no statement about real JEPA encoders or real environments.",
        ],
        "disclaimer": p10.TOY_DISCLAIMER,
    }


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    agg = report["aggregate"]
    lines = [
        "## P10b 差距诊断：解码器地板与 P10 各臂（合成）", "",
        f"- seeds={len(cfg['seeds'])}  seed_base={cfg['seeds'][0]}  shift={cfg['shift']}  "
        f"o_dim={cfg['o_dim']}  obs_noise={cfg['obs_noise']}  z_dim={cfg['z_dim']}",
        f"- decoder: linear ridge alpha={cfg['decoder_alpha']}; MLP hidden={cfg['dec_hidden']} "
        f"steps={cfg['dec_steps']} batch={cfg['dec_batch']} lr={cfg['dec_lr']}",
        "",
        "### 解码器地板（MSE，越低越好；真实 target embedding 解码到观测）", "",
        "| decoder | source_eval floor | target_true floor |",
        "|---|---:|---:|",
    ]
    for kind in DECODERS:
        f = agg["floors"][kind]
        lines.append(
            f"| {kind} | {fmt(f['source_eval_mse']['mean'])} ± {fmt(f['source_eval_mse']['std'])} | "
            f"{fmt(f['target_true_mse']['mean'])} ± {fmt(f['target_true_mse']['std'])} |"
        )
    lines += [
        "",
        "### P10 观测空间 tail MSE（同解码器下）", "",
        "| arm | linear decoder | MLP decoder | latent tail MSE |",
        "|---|---:|---:|---:|",
    ]
    for arm in LATENT_ARMS:
        lines.append(
            f"| {arm} | {fmt(agg['p10_obs_tail'][arm]['linear']['mse_tail']['mean'])} ± "
            f"{fmt(agg['p10_obs_tail'][arm]['linear']['mse_tail']['std'])} | "
            f"{fmt(agg['p10_obs_tail'][arm]['mlp']['mse_tail']['mean'])} ± "
            f"{fmt(agg['p10_obs_tail'][arm]['mlp']['mse_tail']['std'])} | "
            f"{fmt(agg['p10_latent_tail_mse'][arm]['mean'])} |"
        )
    lines += [
        "",
        "### 直接观测 MLP 基线（tail MSE）", "",
        f"- frozen: {fmt(agg['direct_obs']['frozen_mse_tail']['mean'])} ± "
        f"{fmt(agg['direct_obs']['frozen_mse_tail']['std'])}",
        f"- TTT: {fmt(agg['direct_obs']['ttt_mse_tail']['mean'])} ± "
        f"{fmt(agg['direct_obs']['ttt_mse_tail']['std'])}",
        "",
        "### 配对 bootstrap（tail 平方误差差，按轨迹组）", "",
        "| comparison | diff mean | diff std | seeds CI95 upper<0 |",
        "|---|---:|---:|---:|",
    ]
    for key in PAIR_KEYS:
        p = agg["paired"][key]
        lines.append(
            f"| {key} | {fmt(p['diff']['mean'])} | {fmt(p['diff']['std'])} | "
            f"{p['n_seeds_ci95_high_below_zero']}/{p['n_seeds']} |"
        )
    lines += ["", "### 解读", ""]
    for note in report["interpretation"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P10b gap diagnostics (NumPy only)")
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
    p.add_argument("--z-dim", type=int, default=8)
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
    report = run_p10b(
        seeds=args.seeds, seed_base=args.seed_base, dim=args.dim,
        n_actions=args.actions, source_envs=args.source_envs,
        source_n=args.source_n, source_var=args.source_var, shift=args.shift,
        trajectories=args.trajectories, horizon=args.horizon,
        warmup=args.warmup, eval_trajectories=args.eval_trajectories,
        ridge_alpha=args.ridge_alpha, noise=args.noise,
        bootstrap=args.bootstrap, o_dim=args.o_dim, obs_noise=args.obs_noise,
        z_dim=args.z_dim, rep_hidden=args.rep_hidden, rep_steps=args.rep_steps,
        rep_batch=args.rep_batch, rep_lr=args.rep_lr, ema_tau=args.ema_tau,
        rep_ttt_lr=args.rep_ttt_lr, direct_hidden=args.direct_hidden,
        direct_steps=args.direct_steps, direct_batch=args.direct_batch,
        direct_lr=args.direct_lr, direct_ttt_lr=args.direct_ttt_lr,
        grad_clip=args.grad_clip, decoder_alpha=args.decoder_alpha,
        dec_hidden=args.dec_hidden, dec_steps=args.dec_steps,
        dec_batch=args.dec_batch, dec_lr=args.dec_lr,
    )
    tag = f"shift{args.shift:g}"
    md_body = p10.TOY_DISCLAIMER + "\n\n" + _render_md(report)
    paths = write_reports(args.out_dir, "p10b_gap_diag", tag, report,
                          md_body, seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=8))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
