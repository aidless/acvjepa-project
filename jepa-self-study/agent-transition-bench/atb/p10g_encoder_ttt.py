"""P10g: does online encoder adaptation close the P10 observation gap?

P10–P10f ruled out readout TTT inertness, decoder nonlinearity, decoder
capacity (z=8/16/32), and readout loss space (z=8 helps, z=32 hurts). The
remaining suspect is the *frozen source encoder*: target TTT has only ever
adapted the predictor (readout or full), while the online encoder E stayed at
its source-trained weights (and the target encoder stayed frozen too).

P10g changes exactly one thing relative to P10's predictor-TTT arm: the online
encoder E is also updated prequentially on the target stream (predict first,
then take the latent-MSE gradient through the predictor into E), together with
the predictor. The target encoder is still frozen. Encoder/target-encoder
initialization, stream, seeds, decoder, learning rate and the direct
observation MLP-TTT baseline are identical to P10.

Pre-registered criterion: if the encoder+predictor arm's observation tail MSE
is lower than the direct observation MLP-TTT with per-seed bootstrap CI<0 on
all seeds, the frozen encoder was the barrier; if it improves over predictor
TTT but still loses to direct, encoder adaptation helps but is insufficient;
if it does not improve over predictor TTT, this online encoder adaptation is
not the answer in this toy. Synthetic only; no real JEPA/data, no closed loop.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import __version__
from . import p10_rep_ttt as p10
from . import p10e_readout_loss as p10e
from .reporting import write_reports, fmt

METRIC_KEYS = (
    "enc_obs_mse_tail",
    "enc_latent_mse_tail",
    "predictor_obs_mse_tail",
    "readout_obs_mse_tail",
    "frozen_obs_mse_tail",
    "direct_obs_ttt_mse_tail",
)
PAIRED_KEYS = (
    "enc_minus_direct",
    "enc_minus_predictor",
    "enc_minus_readout",
    "enc_minus_frozen",
)


def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def _extract(rep: dict[str, Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {k: [] for k in METRIC_KEYS}
    for key in ("enc_minus_direct", "enc_minus_predictor", "enc_minus_readout",
                "enc_minus_frozen"):
        out[key] = []
    out["enc_minus_direct_ci"] = []
    out["enc_minus_predictor_ci"] = []
    for r in rep["per_seed"]:
        obs = r["one_step_obs"]
        lat = r["one_step_latent"]
        out["enc_obs_mse_tail"].append(obs["rep_encoder_ttt"]["mse_tail"])
        out["enc_latent_mse_tail"].append(lat["rep_encoder_ttt"]["mse_tail"])
        out["predictor_obs_mse_tail"].append(obs["rep_predictor_ttt"]["mse_tail"])
        out["readout_obs_mse_tail"].append(obs["rep_readout_ttt"]["mse_tail"])
        out["frozen_obs_mse_tail"].append(obs["rep_frozen"]["mse_tail"])
        out["direct_obs_ttt_mse_tail"].append(obs["direct_obs_ttt"]["mse_tail"])
        pairs = r["paired"]
        out["enc_minus_direct"].append(
            pairs["rep_encoder_ttt_minus_direct_obs_ttt"]["diff"])
        out["enc_minus_direct_ci"].append(
            pairs["rep_encoder_ttt_minus_direct_obs_ttt"]["ci95_high"])
        out["enc_minus_predictor"].append(
            pairs["rep_encoder_ttt_minus_rep_predictor_ttt_obs"]["diff"])
        out["enc_minus_predictor_ci"].append(
            pairs["rep_encoder_ttt_minus_rep_predictor_ttt_obs"]["ci95_high"])
        out["enc_minus_readout"].append(
            obs["rep_encoder_ttt"]["mse_tail"] - obs["rep_readout_ttt"]["mse_tail"])
        out["enc_minus_frozen"].append(
            obs["rep_encoder_ttt"]["mse_tail"] - obs["rep_frozen"]["mse_tail"])
    return out


def run_p10g(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    kw = p10e._args_to_kwargs(args)
    rep = p10.run_p10(**kw, encoder_ttt=True)
    ext = _extract(rep)
    n_seeds = len(rep["config"]["seeds"])
    metrics = {k: _mean_std(ext[k]) for k in METRIC_KEYS}
    paired: dict[str, Any] = {
        "enc_minus_direct": {
            "diff": _mean_std(ext["enc_minus_direct"]),
            "n_seeds_ci95_high_below_zero": int(
                sum(1 for h in ext["enc_minus_direct_ci"] if h < 0)),
            "n_seeds": n_seeds,
        },
        "enc_minus_predictor": {
            "diff": _mean_std(ext["enc_minus_predictor"]),
            "n_seeds_ci95_high_below_zero": int(
                sum(1 for h in ext["enc_minus_predictor_ci"] if h < 0)),
            "n_seeds": n_seeds,
        },
        "enc_minus_readout": {
            "diff": _mean_std(ext["enc_minus_readout"]),
            "n_seeds_enc_lower": int(
                sum(1 for d in ext["enc_minus_readout"] if d < 0)),
            "n_seeds": n_seeds,
        },
        "enc_minus_frozen": {
            "diff": _mean_std(ext["enc_minus_frozen"]),
            "n_seeds_enc_lower": int(
                sum(1 for d in ext["enc_minus_frozen"] if d < 0)),
            "n_seeds": n_seeds,
        },
    }

    cfg = rep["config"]
    cfg["package_version"] = __version__
    cfg["experiment_kind"] = "synthetic_dynamics_shift_encoder_ttt_diagnostic"
    cfg["closed_loop"] = False
    cfg["elapsed_seconds"] = round(time.perf_counter() - started, 4)
    cfg["semantics"] = (
        "Single-factor extension of P10 predictor-TTT: the online encoder E is "
        "also updated prequentially on the target stream with the latent-MSE "
        "gradient through the predictor; the target encoder stays frozen. "
        "Stream, seeds, source training, decoder, learning rate and the direct "
        "observation MLP-TTT baseline are identical to P10."
    )
    return {
        "config": cfg,
        "metrics": metrics,
        "paired": paired,
        "interpretation": [
            "enc_obs_mse_tail is the primary metric; lower is better.",
            "enc_minus_direct and enc_minus_predictor use per-seed trajectory-group bootstrap CI; the readout/frozen rows report seed-level mean/std and lower-seed counts only.",
            "If enc is lower than direct on all seeds (CI<0), adapting the online encoder closes the observed gap.",
            "If enc improves over predictor-TTT but still loses to direct, encoder adaptation helps but is insufficient; if not, this online encoder adaptation is not the answer in this toy.",
            "Synthetic toy only: 600 source rows, small NumPy encoder; no real JEPA/data, no closed loop.",
        ],
        "disclaimer": p10.TOY_DISCLAIMER,
    }


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        "## P10g 在线 encoder 适应诊断（P10 predictor-TTT 上只加 online E 更新，合成）", "",
        f"- seeds={len(cfg['seeds'])}  seed_base={cfg['seeds'][0]}  shift={cfg['shift']}  "
        f"z_dim={cfg['z_dim']}  o_dim={cfg['o_dim']}  obs_noise={cfg['obs_noise']}",
        f"- 不变：rep_hidden={cfg['rep_hidden']} steps={cfg['rep_steps']} batch={cfg['rep_batch']} "
        f"lr={cfg['rep_lr']} ema_tau={cfg['ema_tau']} rep_ttt_lr={cfg['rep_ttt_lr']}; "
        f"decoder linear alpha={cfg['decoder_alpha']}; direct hidden={cfg['direct_hidden']} "
        f"steps={cfg['direct_steps']} ttt_lr={cfg['direct_ttt_lr']}",
        "- 唯一变化：相对 P10 predictor-TTT（只更新 P），encoder+predictor 臂把 online encoder E 也按预序做 latent-MSE 更新；target encoder 仍冻结。",
        "",
        "### 观测 tail MSE（5 种子均值 ± 标准差）", "",
        "| 臂 | obs mse_tail |", "|---|---:|",
    ]
    labels = {
        "frozen_obs_mse_tail": "rep_frozen",
        "readout_obs_mse_tail": "rep_readout_ttt",
        "predictor_obs_mse_tail": "rep_predictor_ttt（P10 基线）",
        "enc_obs_mse_tail": "**rep_encoder_ttt（P10g）**",
        "direct_obs_ttt_mse_tail": "direct_obs_ttt",
    }
    for k, label in labels.items():
        m = report["metrics"][k]
        lines.append(f"| {label} | {fmt(m['mean'])} ± {fmt(m['std'])} |")
    lines += [
        "",
        "### 配对比较（tail MSE；enc−X<0 表示 enc 更低）", "",
        "| 比较 | diff mean | diff std | enc 更低的种子 / CI<0（direct 行） |",
        "|---|---:|---:|---:|",
    ]
    for k, p in report["paired"].items():
        if "n_seeds_ci95_high_below_zero" in p:
            n = f"CI95 upper<0: {p['n_seeds_ci95_high_below_zero']}/{p['n_seeds']}"
        else:
            n = f"seed-level lower: {p['n_seeds_enc_lower']}/{p['n_seeds']}"
        lines.append(f"| {k} | {fmt(p['diff']['mean'])} | {fmt(p['diff']['std'])} | {n} |")
    lines += ["", "### 解读与边界", ""]
    for note in report["interpretation"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    return p10.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_p10g(args)
    tag = f"shift{args.shift:g}_enc_ttt"
    md_body = p10.TOY_DISCLAIMER + "\n\n" + _render_md(report)
    paths = write_reports(args.out_dir, "p10g_encoder_ttt", tag, report,
                          md_body, seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=8))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
