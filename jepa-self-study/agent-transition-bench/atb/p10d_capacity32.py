"""P10d: final representation-capacity point for the P10 observation gap.

P10c moved ``z_dim`` from 8 to 16: the decoder floor fell from 0.1366 to
0.0561, the P10 readout observation MSE fell from 0.1527 to 0.0955, and the
readout-minus-direct gap halved (0.1078 -> 0.0506) but stayed positive on
every seed. P10d covers the next single-factor point, ``z_dim`` 16 -> 32, on
the same stream, same seeds, same decoders and same direct observation
baseline.

The small arm (z_dim=16) is the large arm of P10c, so this module can verify
continuity against the stored P10c JSON: the z=16 aggregate must match to
floating-point tolerance before the pair is interpreted. Synthetic toy only;
no real JEPA encoder, no real data, no closed loop.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import __version__
from . import p10c_capacity as p10c
from .reporting import write_reports, fmt

CONTINUITY_TOL = 1e-9


def continuity_max_abs_diff(new_small: dict[str, Any], old_large: dict[str, Any]) -> float:
    """Max absolute difference between p10d's small arm and P10c's large arm.

    Both arms are z_dim=16 on identical streams and seeds, so every metric
    mean and std must agree. A missing metric or non-finite value is an error.
    """
    diffs = []
    for key in p10c.METRIC_KEYS:
        a = new_small[key]["mean"]
        b = old_large[key]["mean"]
        if not (np.isfinite(a) and np.isfinite(b)):
            raise ValueError(f"non-finite metric in continuity check: {key}")
        diffs.append(abs(float(a) - float(b)))
    return float(max(diffs))


def run_p10d(
    *,
    p10c_report: Optional[dict[str, Any]] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    report = p10c.run_p10c(z_dim_small=16, z_dim_large=32, **kwargs)
    cfg = report["config"]
    cfg["experiment_kind"] = (
        "synthetic_dynamics_shift_representation_capacity_final_point"
    )
    cfg["semantics"] = (
        "Only z_dim changes between the two arms (16 vs 32); stream, seeds, "
        "decoders and direct observation baseline are identical to P10c. "
        "Floors decode the true target embedding; paired large-minus-small "
        "differences are over the same seeds."
    )
    cfg["elapsed_seconds"] = round(time.perf_counter() - started, 4)
    report["interpretation"] = [
        "Floors are MSE of decoding the true target embedding E_t(o_{t+1}) to o_{t+1}; a lower floor means the representation retains more observation information.",
        "Only z_dim changes; z=16 is the P10c large arm, so the small arm must reproduce it numerically (continuity check).",
        "If the z=32 floor stops improving or the readout observation MSE still exceeds the direct observation MLP-TTT, the P10 line closes as a resolution limit plus negative result under this synthetic observation setup.",
        "Result is synthetic toy only; no real JEPA encoder and no real Agent data.",
    ]
    if p10c_report is not None:
        diff = continuity_max_abs_diff(report["arms"]["cap_small"],
                                       p10c_report["arms"]["cap_large"])
        if diff > CONTINUITY_TOL:
            raise ValueError(
                f"P10c continuity failed: z=16 arm differs by {diff:.3e} "
                f"(tolerance {CONTINUITY_TOL:.0e})"
            )
        cfg["continuity_with_p10c"] = {
            "verified": True,
            "max_abs_diff": diff,
            "tolerance": CONTINUITY_TOL,
            "compared": "p10d.cap_small(z=16) vs p10c.cap_large(z=16)",
        }
    return report


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    arms = report["arms"]
    small, large = "cap_small", "cap_large"
    lines = [
        "## P10d 最后容量点：z_dim 16 → 32（合成）", "",
        f"- seeds={len(cfg['seeds'])}  seed_base={cfg['seed_base']}  shift={cfg['shift']}  "
        f"z_dim: {cfg['z_dim_small']} → {cfg['z_dim_large']}  o_dim={cfg['o_dim']}  obs_noise={cfg['obs_noise']}",
        f"- 其他超参不变：rep_hidden={cfg['rep_hidden']} steps={cfg['rep_steps']} batch={cfg['rep_batch']} "
        f"lr={cfg['rep_lr']} ema_tau={cfg['ema_tau']}; decoder linear alpha={cfg['decoder_alpha']}, "
        f"MLP hidden={cfg['dec_hidden']} steps={cfg['dec_steps']}",
    ]
    cont = cfg.get("continuity_with_p10c")
    if cont:
        lines.append(
            f"- P10c 连续性检查：z=16 小臂 vs P10c 大臂最大绝对差 {cont['max_abs_diff']:.2e} "
            f"（容差 {cont['tolerance']:.0e}）"
        )
    lines += [
        "",
        "### 两臂指标（tail MSE，5 种子均值 ± 标准差）", "",
        "| 指标 | z_dim small | z_dim large | large−small | large 更低的种子 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in p10c.METRIC_KEYS:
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
    p = argparse.ArgumentParser(description="P10d final capacity point z_dim 16 -> 32 (NumPy only)")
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
    p.add_argument("--p10c-json", type=Path, default=None,
                   help="stored P10c report JSON for the z=16 continuity check")
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    p10c_report = None
    if args.p10c_json is not None:
        p10c_report = json.loads(args.p10c_json.read_text(encoding="utf-8"))
    report = run_p10d(
        p10c_report=p10c_report,
        seeds=args.seeds, seed_base=args.seed_base, dim=args.dim,
        n_actions=args.actions, source_envs=args.source_envs,
        source_n=args.source_n, source_var=args.source_var, shift=args.shift,
        trajectories=args.trajectories, horizon=args.horizon,
        warmup=args.warmup, eval_trajectories=args.eval_trajectories,
        ridge_alpha=args.ridge_alpha, noise=args.noise,
        bootstrap=args.bootstrap, o_dim=args.o_dim, obs_noise=args.obs_noise,
        rep_hidden=args.rep_hidden, rep_steps=args.rep_steps,
        rep_batch=args.rep_batch, rep_lr=args.rep_lr, ema_tau=args.ema_tau,
        rep_ttt_lr=args.rep_ttt_lr, direct_hidden=args.direct_hidden,
        direct_steps=args.direct_steps, direct_batch=args.direct_batch,
        direct_lr=args.direct_lr, direct_ttt_lr=args.direct_ttt_lr,
        grad_clip=args.grad_clip, decoder_alpha=args.decoder_alpha,
        dec_hidden=args.dec_hidden, dec_steps=args.dec_steps,
        dec_batch=args.dec_batch, dec_lr=args.dec_lr,
    )
    tag = f"shift{report['config']['shift']:g}_z16to32"
    md_body = p10c.p10b.p10.TOY_DISCLAIMER + "\n\n" + _render_md(report)
    paths = write_reports(args.out_dir, "p10d_capacity32", tag, report,
                          md_body, seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=8))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
