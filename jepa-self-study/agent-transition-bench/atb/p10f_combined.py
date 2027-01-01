"""P10f: does the P10e readout-loss fix transfer to the z=32 representation?

P10e (z_dim=8) found that observation-aligned readout TTT halves the gap to
the direct observation MLP-TTT (0.1527 -> 0.1010), while P10d found that
z_dim=32 halves it again in the latent-loss configuration (0.0955 -> 0.0717).
P10f asks whether these two single-axis improvements combine, or interact.

At fixed z_dim=32, the only between-arm change is still the readout-TTT loss
(latent MSE to E_t(o_{t+1}) vs observation MSE through the source-fit ridge
decoder D), so the loss effect is isolated. The latent arm must reproduce
P10d's z=32 arm (readout, direct and readout-minus-direct mean/std) and a
--p10d-json gate fails closed if it does not. Stream, seeds, encoder/target
encoder, decoder, learning rate and direct observation baseline are identical.

Pre-registered reading: if the obs arm lowers observation tail MSE on all
seeds at z=32, the P10e fix transfers and capacity/loss effects add; if the
obs arm is worse, loss space and capacity interact. Either way this is a
synthetic toy diagnostic, not a real JEPA/data result.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

from . import __version__
from . import p10_rep_ttt as p10
from . import p10e_readout_loss as p10e
from .reporting import write_reports

CONTINUITY_TOL = 1e-9


def continuity_pairs(rep: dict[str, Any], p10d_report: dict[str, Any]) -> list[tuple[str, float, float]]:
    latent = rep["arms"]["latent"]
    ref = p10d_report["arms"]["cap_large"]
    return [
        ("readout_mean", latent["obs_readout_mse_tail"]["mean"],
         ref["obs_readout_linear"]["mean"]),
        ("readout_std", latent["obs_readout_mse_tail"]["std"],
         ref["obs_readout_linear"]["std"]),
        ("direct_mean", latent["direct_obs_ttt_mse_tail"]["mean"],
         ref["direct_obs_ttt"]["mean"]),
        ("direct_std", latent["direct_obs_ttt_mse_tail"]["std"],
         ref["direct_obs_ttt"]["std"]),
        ("gap_mean", latent["readout_minus_direct_diff"]["mean"],
         ref["readout_minus_direct"]["diff"]["mean"]),
        ("gap_std", latent["readout_minus_direct_diff"]["std"],
         ref["readout_minus_direct"]["diff"]["std"]),
    ]


def continuity_max_abs_diff(rep: dict[str, Any], p10d_report: dict[str, Any]) -> float:
    return max(abs(float(a) - float(b))
               for _, a, b in continuity_pairs(rep, p10d_report))


def run_p10f(args: argparse.Namespace,
             p10d_report: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    started = time.perf_counter()
    if int(args.z_dim) != 32:
        raise ValueError("P10f fixes z_dim=32")
    report = p10e.run_p10e(args)
    cfg = report["config"]
    cfg["package_version"] = __version__
    cfg["experiment_kind"] = "synthetic_dynamics_shift_readout_loss_capacity_interaction"
    cfg["closed_loop"] = False
    cfg["semantics"] = (
        "At fixed z_dim=32, only the readout-TTT loss changes: latent MSE to "
        "E_t(o_{t+1}) vs observation MSE through the same source-fit ridge "
        "decoder D. Stream, seeds, encoder/target encoder, decoder, learning "
        "rate and direct observation baseline are identical; the latent arm "
        "must reproduce P10d's z=32 arm."
    )
    cfg["elapsed_seconds"] = round(time.perf_counter() - started, 4)
    report["interpretation"] = [
        "The latent arm at z=32 must reproduce P10d's large arm (readout, direct, gap mean/std); verified by the --p10d-json gate or omitted when not supplied.",
        "P10e at z=8 found the observation-aligned readout halved the gap; P10f tests whether that fix transfers to z=32.",
        "If obs_readout_mse_tail is lower than the latent arm on all seeds at z=32, the two fixes combine; if it is higher, loss space and capacity interact.",
        "Best-known-configuration check only; still synthetic toy, no real JEPA encoder, no real Agent data, no closed loop.",
    ]
    if p10d_report is not None:
        diff = continuity_max_abs_diff(report, p10d_report)
        if diff > CONTINUITY_TOL:
            raise ValueError(
                f"P10d continuity failed: z=32 latent arm differs by {diff:.3e} "
                f"(tolerance {CONTINUITY_TOL:.0e})"
            )
        cfg["continuity_with_p10d"] = {
            "verified": True,
            "max_abs_diff": diff,
            "tolerance": CONTINUITY_TOL,
            "compared": "p10f.latent(z=32) vs p10d.cap_large(z=32)",
        }
    return report


def _render_md(report: dict[str, Any]) -> str:
    # p10e's renderer already shows the two arms; prepend the P10f title.
    md = p10e._render_md(report)
    md = md.replace(
        "## P10e Readout-TTT 损失空间诊断（仅改 readout 的梯度损失，合成）",
        "## P10f z=32 下的 readout 损失空间检验（交互诊断，合成）",
    )
    lines = md.splitlines()
    cont = report["config"].get("continuity_with_p10d")
    if cont:
        lines.insert(5, f"- P10d 连续性检查：latent 臂 vs P10d z=32 大臂最大绝对差 "
                        f"{cont['max_abs_diff']:.2e}（容差 {cont['tolerance']:.0e}）")
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    p10d_json = None
    if "--p10d-json" in argv:
        i = argv.index("--p10d-json")
        if i + 1 >= len(argv):
            raise SystemExit("--p10d-json needs a path")
        p10d_json = argv[i + 1]
        del argv[i:i + 2]
    args = p10.parse_args(["--z-dim", "32"] + argv)
    if int(args.z_dim) != 32:
        raise SystemExit("P10f fixes z_dim=32 (do not pass --z-dim other than 32)")
    args.p10d_json = p10d_json
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    p10d_report = None
    if getattr(args, "p10d_json", None):
        p10d_report = json.loads(Path(args.p10d_json).read_text(encoding="utf-8"))
    report = run_p10f(args, p10d_report)
    tag = f"shift{args.shift:g}_z32_interaction"
    md_body = p10.TOY_DISCLAIMER + "\n\n" + _render_md(report)
    paths = write_reports(args.out_dir, "p10f_combined", tag, report,
                          md_body, seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=8))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
