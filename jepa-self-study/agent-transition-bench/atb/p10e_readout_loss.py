"""P10e: is the P10 residual gap due to the readout TTT loss space?

P10/P10b/P10c/P10d closed the P10 line as a negative result: representation
capacity and decoder nonlinearity were ruled out (the z=32 decoder floor is
0.0095, far below the direct observation MLP-TTT 0.0449), yet the P10 readout
TTT still loses in observation space (0.0717 vs 0.0449 on shift 0.6).
What remains is the online adaptation procedure itself.

This module changes exactly one thing: the readout TTT gradient. The baseline
updates the readout on latent MSE to E_t(o_{t+1}); the obs-aligned arm updates
it on observation MSE through the same source-fit ridge decoder D. Everything
else is identical: stream, seeds, encoder/target encoder, decoder, learning
rate, direct observation baseline, and the prequential predict-then-update
order. D is fit on source embeddings only and applied unchanged, and the
update uses only the current observation, so no target labels leak.

Pre-registered criterion: if the obs-aligned readout's observation tail MSE
is lower than the latent-loss arm on all seeds (paired CI<0) and its gap to
the direct observation MLP-TTT closes, the readout loss space was the limiting
factor; if the readout-minus-direct CI still stays above zero, loss-space
mismatch is not the main residual gap. Synthetic toy only; no real JEPA/data.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import __version__
from . import p10_rep_ttt as p10
from .reporting import write_reports, fmt

MODES = ("latent", "obs")
METRIC_KEYS = (
    "obs_readout_mse_tail",
    "latent_readout_mse_tail",
    "obs_predictor_mse_tail",
    "obs_frozen_mse_tail",
    "direct_obs_ttt_mse_tail",
    "readout_minus_direct_diff",
)


def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def _extract(report: dict[str, Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {k: [] for k in METRIC_KEYS}
    out["readout_minus_direct_ci_high"] = []
    for r in report["per_seed"]:
        out["obs_readout_mse_tail"].append(
            r["one_step_obs"]["rep_readout_ttt"]["mse_tail"])
        out["latent_readout_mse_tail"].append(
            r["one_step_latent"]["rep_readout_ttt"]["mse_tail"])
        out["obs_predictor_mse_tail"].append(
            r["one_step_obs"]["rep_predictor_ttt"]["mse_tail"])
        out["obs_frozen_mse_tail"].append(
            r["one_step_obs"]["rep_frozen"]["mse_tail"])
        out["direct_obs_ttt_mse_tail"].append(
            r["one_step_obs"]["direct_obs_ttt"]["mse_tail"])
        p = r["paired"]["rep_readout_ttt_minus_direct_obs_ttt"]
        out["readout_minus_direct_diff"].append(p["diff"])
        out["readout_minus_direct_ci_high"].append(p["ci95_high"])
    return out


def _args_to_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kw = vars(args).copy()
    kw.pop("out_dir", None)
    kw.pop("p10d_json", None)
    if "actions" in kw:
        kw["n_actions"] = kw.pop("actions")
    return kw


def run_p10e(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    kw = _args_to_kwargs(args)
    reports = {
        mode: p10.run_p10(**kw, readout_loss=mode)
        for mode in MODES
    }
    extracted = {mode: _extract(reports[mode]) for mode in MODES}
    n_seeds = len(reports["latent"]["config"]["seeds"])

    arms: dict[str, Any] = {}
    for mode in MODES:
        agg = {k: _mean_std(extracted[mode][k]) for k in METRIC_KEYS}
        ci = extracted[mode]["readout_minus_direct_ci_high"]
        agg["readout_minus_direct"] = {
            "diff": _mean_std(extracted[mode]["readout_minus_direct_diff"]),
            "n_seeds_ci95_high_below_zero": int(sum(1 for h in ci if h < 0)),
            "n_seeds": n_seeds,
        }
        arms[mode] = agg

    paired: dict[str, Any] = {}
    for k in METRIC_KEYS:
        diffs = [extracted["obs"][k][i] - extracted["latent"][k][i]
                 for i in range(n_seeds)]
        paired[k] = {
            "obs_minus_latent": _mean_std(diffs),
            "n_seeds_obs_lower": int(sum(1 for d in diffs if d < 0)),
            "n_seeds": n_seeds,
        }

    cfg = copy.deepcopy(reports["latent"]["config"])
    cfg["package_version"] = __version__
    cfg["experiment_kind"] = "synthetic_dynamics_shift_readout_loss_diagnostic"
    cfg["closed_loop"] = False
    cfg["readout_loss_arms"] = list(MODES)
    cfg["elapsed_seconds"] = round(time.perf_counter() - started, 4)
    cfg["semantics"] = (
        "Only the readout-TTT loss changes: latent arm updates on MSE to "
        "E_t(o_{t+1}); obs arm updates on observation MSE through the same "
        "source-fit ridge decoder D. Stream, seeds, encoder/target encoder, "
        "decoder, learning rate, prequential order and direct observation "
        "MLP-TTT are identical. D is source-only and the update uses only the "
        "current observation; no target labels leak."
    )
    return {
        "config": cfg,
        "arms": arms,
        "paired_obs_minus_latent": paired,
        "interpretation": [
            "obs_readout_mse_tail is the primary metric; lower is better.",
            "latent_readout_mse_tail is not comparable across loss arms in isolation; it is shown to see how observation-aligned updates trade latent error for observation error.",
            "If the obs arm reduces obs_readout_mse_tail (paired obs-low on all seeds) and its readout-minus-direct CI closes, readout loss-space mismatch was the limiting factor.",
            "If the obs arm still loses to direct observation MLP-TTT (0/5 CI<0 or gap still positive), loss-space mismatch is not the main residual gap in this toy.",
            "Synthetic toy only: no real JEPA encoder, no real Agent stream, no closed loop.",
        ],
        "disclaimer": p10.TOY_DISCLAIMER,
    }


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    arms = report["arms"]
    lines = [
        "## P10e Readout-TTT 损失空间诊断（仅改 readout 的梯度损失，合成）", "",
        f"- seeds={len(cfg['seeds'])}  seed_base={cfg['seeds'][0]}  shift={cfg['shift']}  "
        f"z_dim={cfg['z_dim']}  o_dim={cfg['o_dim']}  obs_noise={cfg['obs_noise']}",
        f"- 不变：rep_hidden={cfg['rep_hidden']} steps={cfg['rep_steps']} batch={cfg['rep_batch']} "
        f"lr={cfg['rep_lr']} ema_tau={cfg['ema_tau']} rep_ttt_lr={cfg['rep_ttt_lr']}; "
        f"direct hidden={cfg['direct_hidden']} steps={cfg['direct_steps']} lr={cfg['direct_lr']}; "
        f"decoder linear alpha={cfg['decoder_alpha']}",
        "- latent arm：readout 用对 `E_t(o_{t+1})` 的 latent MSE 更新；obs arm：readout 用经 source-fit ridge 解码器 D 的观测 MSE 更新。D 仅源训练、更新只用当前观测。",
        "",
        "### 两臂指标（tail MSE，5 种子均值 ± 标准差）", "",
        "| 指标 | latent arm | obs arm | obs−latent | obs 更低的种子 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in METRIC_KEYS:
        l = arms["latent"][k]
        o = arms["obs"][k]
        p = report["paired_obs_minus_latent"][k]
        lines.append(
            f"| {k} | {fmt(l['mean'])} ± {fmt(l['std'])} | {fmt(o['mean'])} ± {fmt(o['std'])} | "
            f"{fmt(p['obs_minus_latent']['mean'])} | {p['n_seeds_obs_lower']}/{p['n_seeds']} |"
        )
    lines += [
        "",
        "### readout TTT − direct obs TTT（同臂配对 bootstrap）", "",
        "| arm | diff mean | diff std | CI95 upper<0 seeds |",
        "|---|---:|---:|---:|",
    ]
    for mode in MODES:
        r = arms[mode]["readout_minus_direct"]
        lines.append(
            f"| {mode} | {fmt(r['diff']['mean'])} | {fmt(r['diff']['std'])} | "
            f"{r['n_seeds_ci95_high_below_zero']}/{r['n_seeds']} |"
        )
    lines += ["", "### 解读与边界", ""]
    for note in report["interpretation"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    return p10.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_p10e(args)
    tag = f"shift{args.shift:g}_latentvsobs"
    md_body = p10.TOY_DISCLAIMER + "\n\n" + _render_md(report)
    paths = write_reports(args.out_dir, "p10e_readout_loss", tag, report,
                          md_body, seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=8))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
