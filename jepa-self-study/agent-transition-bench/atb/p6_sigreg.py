"""P6: SIGReg (signature / characteristic-function regularization) toy experiment.

NumPy-only teaching implementation following the verified LeJEPA
(arXiv:2511.08544v3) official snippet:

  1. Random unit projection directions ``A in R^{D x S}`` (columns normalized);
     embedding ``Z in R^{N x D}`` projected to S scalars ``Y = Z @ A`` (N x S).
  2. Grid ``t = linspace(-5, 5, 17)``; target feature function
     ``phi(t) = exp(-0.5 t^2)`` (standard Gaussian characteristic function).
  3. Empirical characteristic function
     ``ecf[s, j] = mean_n exp(i y_{n,s} t_j)`` (S x 17 complex).
  4. Loss: trapezoid-weighted complex L2 error ``|ecf - phi|^2`` along t,
     averaged over the S projection directions.
  5. Analytic gradient: per projection scalar y, ``c = mean cos(ty)``,
     ``s = mean sin(ty)``; ``dc/dy = -(1/N) t sin(ty)``,
     ``ds/dy = (1/N) t cos(ty)``; dL/dy back-propagates to Z via ``A.T``
     (``dZ = dY @ A.T``). Finite-difference consistency is checked in tests.

This is NOT a plain variance/covariance (VICReg-style) regularizer; those are
kept as a separate comparison variant.

Variants:
  - ``none``: prediction MSE only.
  - ``vicreg``: prediction MSE + VICReg variance/covariance regularization.
  - ``sigreg``: SIGReg objective only (encoder distribution matching).
  - ``sigreg_pred``: prediction MSE + SIGReg weight (full teaching version).

Compliance: synthetic toy on random projections; not the official PyTorch
implementation; not ImageNet or real-vision results; no real Agent world model.
NumPy + stdlib only; offline; ``closed_loop=false``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import __version__, metrics
from .p5_neural_jepa import (
    make_jepa_data,
    split_random,
    split_heldout_action,
    encode_actions,
    _init_params,
    _init_target,
    _encoder,
    _predictor,
    _Adam,
    participation_ratio,
    linear_probe_r2,
    _var_cov_reg,
    _ema_update,
)
from .reporting import write_reports, fmt

TOY_DISCLAIMER = (
    "【合成玩具实验】本报告由 atb 包内合成数据与手写 NumPy 小模型生成；"
    "SIGReg 为小规模教学近似复现，不是官方 PyTorch 实现，不代表 ImageNet 或真实视觉结果，"
    "也不构成真实 Agent 世界模型训练。指标仅用于验证离线训练管线、正则对照与基线行为。"
)

METRIC_KEYS = [
    "train_loss_tail", "mse", "cosine", "var_ratio",
    "eff_rank", "probe_r2", "reg_value",
]

VARIANTS = [
    ("none", {"objective": "none", "use_action": True, "ema": True}),
    ("vicreg", {"objective": "vicreg", "use_action": True, "ema": True}),
    ("sigreg", {"objective": "sigreg", "use_action": True, "ema": True}),
    ("sigreg_pred", {"objective": "sigreg_pred", "use_action": True, "ema": True}),
]

# Fixed integration grid (17 points over [-5, 5]) per the reference snippet.
T_GRID = np.linspace(-5.0, 5.0, 17)
TARGET_ECF = np.exp(-0.5 * T_GRID ** 2)  # standard Gaussian characteristic function (real)


def _trapezoid_weights(t: np.ndarray) -> np.ndarray:
    dt = float(t[1] - t[0])
    w = np.full(len(t), dt)
    w[0] = dt / 2.0
    w[-1] = dt / 2.0
    return w


TRAP_W = _trapezoid_weights(T_GRID)


def random_projection_matrix(rng: np.random.Generator, dim: int, n_proj: int
                             ) -> np.ndarray:
    """Random D x S matrix with unit-norm columns (projection directions)."""
    A = rng.normal(0.0, 1.0, (dim, n_proj))
    A /= np.linalg.norm(A, axis=0, keepdims=True) + 1e-12
    return A


def empirical_ecf(y: np.ndarray, t: np.ndarray = T_GRID) -> np.ndarray:
    """Empirical characteristic function ``ecf[s, j] = mean_n exp(i y_ns t_j)``.

    Returns a complex array of shape (S, T).
    """
    ty = y[:, :, None] * t[None, None, :]
    return np.cos(ty).mean(axis=0) + 1j * np.sin(ty).mean(axis=0)


def sigreg_loss_and_grad(
    z: np.ndarray,
    proj: np.ndarray,
    t: np.ndarray = T_GRID,
    target: np.ndarray = TARGET_ECF,
    trap_w: np.ndarray = TRAP_W,
) -> tuple[float, np.ndarray]:
    """SIGReg characteristic-function loss and analytic gradient w.r.t. Z.

    Parameters
    ----------
    z : (N, D) embedding batch.
    proj : (D, S) unit-column projection matrix.

    Returns
    -------
    loss : scalar mean over S of trapezoid-weighted complex L2 ECF error.
    grad_z : (N, D) analytic gradient dL/dZ = dY @ A.T.
    """
    n, dim = z.shape
    n_proj = proj.shape[1]
    y = z @ proj  # N x S

    ty = y[:, :, None] * t[None, None, :]  # N x S x T
    cos_t = np.cos(ty)
    sin_t = np.sin(ty)
    ecf = empirical_ecf(y, t)
    c, s = ecf.real, ecf.imag
    residual = ecf - target[None, :]

    w = trap_w[None, :]
    loss = float((w * (residual.real ** 2 + residual.imag ** 2)).sum() / n_proj)

    # dL/dc, dL/ds (S x T).
    dl_dc = 2.0 * w * residual.real / n_proj
    dl_ds = 2.0 * w * residual.imag / n_proj

    # Per-sample derivatives: dc/dy = -(1/N) t sin(ty); ds/dy = (1/N) t cos(ty).
    d_term_c = -(t[None, None, :] / n) * sin_t
    d_term_s = (t[None, None, :] / n) * cos_t
    dy = (np.einsum("sj,nsj->ns", dl_dc, d_term_c)
          + np.einsum("sj,nsj->ns", dl_ds, d_term_s))
    grad_z = dy @ proj.T
    return loss, grad_z


def _init_head(rng: np.random.Generator, z_dim: int) -> dict[str, np.ndarray]:
    """Optional unbounded linear projection head for SIGReg Gaussian matching."""
    return {
        "H_W": rng.normal(0.0, np.sqrt(2.0 / z_dim), (z_dim, z_dim)),
        "H_b": np.zeros(z_dim),
    }


def _head_forward(z: np.ndarray, head: dict[str, np.ndarray]) -> np.ndarray:
    return z @ head["H_W"] + head["H_b"]


def _evaluate(data, tr, te, params, target, head, use_action, a_te, proj) -> dict[str, float]:
    _, z0_te = _encoder(data["o0"][te], params)
    _, z1t_te = _encoder(data["o1"][te], target)

    x_te = z0_te if not use_action else np.concatenate([z0_te, a_te], axis=1)
    _, _, pred = _predictor(x_te, params)

    h0_te = _head_forward(z0_te, head) if head is not None else z0_te

    mse_val = metrics.mse(pred, z1t_te)
    cos_val = metrics.cosine_mean(pred, z1t_te)
    var_ratio = metrics.variance_ratio(h0_te, z1t_te)
    eff_rank = participation_ratio(h0_te)

    _, z0_tr = _encoder(data["o0"][tr], params)
    probe_r2 = linear_probe_r2(z0_tr, data["s0"][tr], z0_te, data["s0"][te])

    true_index = np.arange(len(te))
    hit5 = metrics.hit_at_k(pred, z1t_te, true_index, k=5)

    sig_loss, _ = sigreg_loss_and_grad(h0_te, proj)
    _, var_loss, cov_loss = _var_cov_reg(h0_te, 1.0, 25.0, 1.0)

    return {
        "mse": mse_val, "cosine": cos_val, "var_ratio": var_ratio,
        "eff_rank": eff_rank, "probe_r2": probe_r2, "hit_at_5": hit5,
        "reg_value": 0.0,
        "_sigreg": sig_loss, "_vicreg": var_loss + cov_loss,
    }


def run_variant(data, tr, te, cfg: dict[str, Any], variant: str) -> dict[str, Any]:
    objective = cfg["objective"]
    use_action = cfg["use_action"]
    use_ema = cfg["ema"]
    z_dim, a_dim = cfg["z_dim"], cfg["a_dim"]

    rng = np.random.default_rng(cfg["seed"] + 600)
    params = _init_params(rng, cfg["o_dim"], z_dim, a_dim, cfg["hidden"], use_action)
    target = _init_target(params)
    head = _init_head(rng, z_dim) if cfg["use_head"] else None
    proj = random_projection_matrix(rng, z_dim, cfg["n_proj"])

    opt_params = dict(params)
    if head is not None:
        opt_params.update(head)
    opt = _Adam(opt_params, lr=cfg["lr"], clip=cfg["grad_clip"])

    seen = set(int(x) for x in data["act_idx"][tr].tolist())
    a_all = encode_actions(data["act_idx"], seen, a_dim)
    a_tr, a_te = a_all[tr], a_all[te]

    losses: list[float] = []
    reg_values: list[float] = []

    for step in range(cfg["steps"]):
        bi = rng.choice(tr, size=cfg["batch"], replace=False)
        o0, o1 = data["o0"][bi], data["o1"][bi]
        a_b = a_all[bi]

        _, z0 = _encoder(o0, params)
        _, z1t = _encoder(o1, target)  # detached target; no gradient path
        h0 = _head_forward(z0, head) if head is not None else z0

        x = z0 if not use_action else np.concatenate([z0, a_b], axis=1)
        h_pre, h, pred = _predictor(x, params)

        n, dz = pred.shape
        mse_grad = 2.0 * (pred - z1t) / (n * dz)
        mse_loss = float(((pred - z1t) ** 2).mean())

        grads: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in opt_params.items()}
        dz_encoder = np.zeros_like(z0)
        reg_value = 0.0

        # --- Prediction MSE path (predictor + encoder) --------------------- #
        if objective in ("none", "vicreg", "sigreg_pred"):
            grads["P_W2"] = h.T @ mse_grad
            grads["P_b2"] = mse_grad.sum(axis=0)
            dh = mse_grad @ params["P_W2"].T
            dh[h_pre <= 0] = 0.0
            grads["P_W1"] = x.T @ dh
            grads["P_b1"] = dh.sum(axis=0)
            dx = dh @ params["P_W1"].T
            dz_pred = dx[:, :z_dim]
            dz_encoder = dz_encoder + dz_pred

        # --- Regularizer paths -------------------------------------------- #
        if objective == "vicreg":
            reg_g, var_loss, cov_loss = _var_cov_reg(
                z0, cfg["gamma"], cfg["var_w"], cfg["cov_w"])
            dz_encoder = dz_encoder + reg_g
            reg_value = var_loss + cov_loss

        if objective in ("sigreg", "sigreg_pred"):
            sig_loss, dH = sigreg_loss_and_grad(h0, proj)
            if head is not None:
                grads["H_W"] = z0.T @ dH
                grads["H_b"] = dH.sum(axis=0)
                dz_head = dH @ head["H_W"].T
            else:
                dz_head = dH
            dz_encoder = dz_encoder + cfg["sigreg_w"] * dz_head
            reg_value = sig_loss

        # --- Encoder gradient ---------------------------------------------- #
        d_pre = dz_encoder * (1.0 - z0 ** 2)
        grads["E_W"] = o0.T @ d_pre
        grads["E_b"] = d_pre.sum(axis=0)

        total_loss = mse_loss if objective in ("none", "vicreg") else 0.0
        if objective == "vicreg":
            total_loss = mse_loss + reg_value
        elif objective == "sigreg":
            total_loss = reg_value
        elif objective == "sigreg_pred":
            total_loss = mse_loss + cfg["sigreg_w"] * reg_value
        losses.append(total_loss)
        reg_values.append(reg_value)

        opt.step(opt_params, grads)

        if use_ema:
            _ema_update(target, params, cfg["ema_tau"])
        else:
            target["E_W"] = params["E_W"].copy()
            target["E_b"] = params["E_b"].copy()

    tail = losses[-max(1, cfg["steps"] // 10):]
    head_loss = losses[:max(1, cfg["steps"] // 10)]

    metrics_out = _evaluate(data, tr, te, params, target, head, use_action, a_te, proj)
    metrics_out["train_loss_tail"] = float(np.mean(tail))
    metrics_out["train_loss_head"] = float(np.mean(head_loss))
    metrics_out["reg_value"] = float(np.mean(reg_values[-max(1, cfg["steps"] // 10):]))
    return {"seed": cfg["seed"], "variant": variant, "metrics": metrics_out}


def _aggregate(seed_results: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for metric in METRIC_KEYS:
        vals = np.array([r["metrics"][metric] for r in seed_results], dtype=np.float64)
        vals = vals[~np.isnan(vals)]
        out[metric] = {
            "mean": float(np.mean(vals)) if len(vals) else float("nan"),
            "std": float(np.std(vals)) if len(vals) else float("nan"),
        }
    return out


def run_p6(mode: str, seeds: int, seed_base: int, steps: int, batch: int, n_data: int,
           s_dim: int, a_dim: int, o_dim: int, z_dim: int, hidden: int,
           n_proj: int, use_head: bool, lr: float, ema_tau: float,
           sigreg_w: float, var_w: float, cov_w: float, gamma: float,
           grad_clip: float) -> dict[str, Any]:
    started = time.perf_counter()
    seeds_list = list(range(seed_base, seed_base + seeds))
    held = a_dim - 1

    base_cfg = {
        "steps": steps, "batch": batch, "o_dim": o_dim, "z_dim": z_dim,
        "s_dim": s_dim, "a_dim": a_dim, "hidden": hidden, "lr": lr,
        "ema_tau": ema_tau, "sigreg_w": sigreg_w, "var_w": var_w,
        "cov_w": cov_w, "gamma": gamma, "grad_clip": grad_clip,
        "n_proj": n_proj, "use_head": use_head,
    }

    per_variant: dict[str, list[dict[str, Any]]] = {}
    aggregate: dict[str, Any] = {}

    for variant, vcfg in VARIANTS:
        seed_results: list[dict[str, Any]] = []
        for seed in seeds_list:
            data = make_jepa_data(seed, n=n_data, s_dim=s_dim, a_dim=a_dim, o_dim=o_dim)
            if mode == "random":
                tr, te = split_random(data, seed)
            elif mode == "held_out_action":
                tr, te = split_heldout_action(data, held)
            else:
                raise ValueError(f"unknown mode: {mode!r}")
            cfg = {**base_cfg, "seed": seed, **vcfg}
            seed_results.append(run_variant(data, tr, te, cfg, variant))
        per_variant[variant] = seed_results
        aggregate[variant] = {"config": dict(vcfg), "mean": _aggregate(seed_results)}

    elapsed = time.perf_counter() - started

    boundary_note = ""
    if mode == "held_out_action":
        boundary_note = (
            "Held-out action: the unseen action's one-hot row is all-zero at test time. "
            "Lower action-conditioned performance on this split is a coverage boundary, "
            "not a SIGReg or encoder failure.")

    head_note = (
        "Encoder uses a bounded tanh activation, whose embedding cannot match an "
        "unbounded N(0,1) distribution exactly. The optional unbounded linear head "
        "produces the SIGReg embedding when --head is set; without the head, SIGReg "
        "matches a bounded tanh marginal rather than a standard Gaussian."
    )

    return {
        "config": {
            "package_version": __version__,
            "mode": mode,
            "seeds": seeds_list,
            "n_data": n_data,
            "s_dim": s_dim, "a_dim": a_dim, "o_dim": o_dim, "z_dim": z_dim,
            "hidden": hidden, "steps": steps, "batch": batch, "lr": lr,
            "ema_tau": ema_tau, "sigreg_w": sigreg_w, "var_w": var_w,
            "cov_w": cov_w, "gamma": gamma, "grad_clip": grad_clip,
            "n_projections": n_proj,
            "grid_points": len(T_GRID),
            "grid_range": [-5.0, 5.0],
            "target_feature": "exp(-0.5 t^2) standard Gaussian characteristic function",
            "head_enabled": use_head,
            "teacher_forced": "not_applicable",
            "closed_loop": False,
            "experiment_kind": "synthetic_toy_sigreg",
            "semantics": ("Offline self-supervised embedding regularizer comparison; "
                          "no action is selected by the model, no control signal is "
                          "issued, and no closed-loop episode is executed."),
            "elapsed_seconds": round(elapsed, 4),
        },
        "aggregate": aggregate,
        "per_seed": per_variant,
        "boundary_note": boundary_note,
        "head_note": head_note,
        "interpretation": [
            "SIGReg matches the Gaussian characteristic function on S random unit projections; it is not a variance/covariance regularizer.",
            "The sigreg_pred variant keeps prediction MSE as the main objective and adds SIGReg as an embedding regularizer.",
            "VICReg comparison uses separate variance hinge and covariance decorrelation terms.",
            "Embedded variance ratio and effective rank report collapse symptoms; probe R² reports how recoverable the latent state remains.",
            "Toy NumPy approximation; not the official PyTorch SIGReg/JEPA implementation.",
        ],
        "disclaimer": TOY_DISCLAIMER,
    }


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        "## P6 SIGReg 防坍塌玩具实验结果（合成）", "",
        f"- experiment_kind=`{cfg['experiment_kind']}`  mode=`{cfg['mode']}`  seeds={cfg['seeds']}",
        f"- n_data={cfg['n_data']} s_dim={cfg['s_dim']} a_dim={cfg['a_dim']} o_dim={cfg['o_dim']} "
        f"z_dim={cfg['z_dim']} hidden={cfg['hidden']}",
        f"- projections S={cfg['n_projections']}  grid={cfg['grid_points']} points "
        f"over {cfg['grid_range']}  target=`{cfg['target_feature']}`",
        f"- head_enabled={cfg['head_enabled']}  steps={cfg['steps']} batch={cfg['batch']} "
        f"lr={cfg['lr']} sigreg_w={cfg['sigreg_w']}",
        f"- teacher_forced={cfg['teacher_forced']}  closed_loop={cfg['closed_loop']}",
        f"- 语义：{cfg['semantics']}",
        f"- 训练耗时：{cfg['elapsed_seconds']} s",
        "",
        "### 正则对照（跨 seed mean/std）", "",
        "| Variant | Objective | train_loss_tail | MSE | cosine | var_ratio | eff_rank | probe_r2 | reg_value |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, block in report["aggregate"].items():
        m = block["mean"]
        row = [
            variant, block["config"]["objective"],
            fmt(m["train_loss_tail"]["mean"]), fmt(m["mse"]["mean"]),
            fmt(m["cosine"]["mean"]), fmt(m["var_ratio"]["mean"]),
            fmt(m["eff_rank"]["mean"]), fmt(m["probe_r2"]["mean"]),
            fmt(m["reg_value"]["mean"]),
        ]
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "### SIGReg 口径", "",
              "- Projection: random D×S matrix with unit-norm columns; Y = Z @ A.",
              "- ECF: ecf[s,j] = mean_n exp(i y_ns t_j); loss = (1/S) Σ_s Σ_j w_j |ecf_sj − φ_j|² with trapezoid weights.",
              "- Analytic gradient: dL/dy from c/s derivatives; dZ = dY @ A.T (finite-difference consistency tested in `tests/test_p6.py`).",
              "- **reg_value**: SIGReg loss for `sigreg` / `sigreg_pred`; VICReg var+cov total for `vicreg`; 0 for `none`.",
              "", f"- 激活边界：{report['head_note']}", ""]
    if report["boundary_note"]:
        lines += ["### 动作留出边界", "", f"- {report['boundary_note']}", ""]
    lines += ["### 解读", ""]
    for note in report["interpretation"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P6 SIGReg toy experiment (NumPy only)")
    p.add_argument("--mode", choices=["random", "held_out_action"], default="random")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--seed-base", type=int, default=60)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--n-data", type=int, default=2048)
    p.add_argument("--s-dim", type=int, default=8)
    p.add_argument("--actions", type=int, default=4)
    p.add_argument("--o-dim", type=int, default=48)
    p.add_argument("--z-dim", type=int, default=12)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--projections", type=int, default=24)
    p.add_argument("--head", action="store_true", default=True)
    p.add_argument("--no-head", dest="head", action="store_false")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ema-tau", type=float, default=0.996)
    p.add_argument("--sigreg-w", type=float, default=1.0)
    p.add_argument("--var-w", type=float, default=25.0)
    p.add_argument("--cov-w", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_p6(
        mode=args.mode, seeds=args.seeds, seed_base=args.seed_base,
        steps=args.steps, batch=args.batch, n_data=args.n_data,
        s_dim=args.s_dim, a_dim=args.actions, o_dim=args.o_dim, z_dim=args.z_dim,
        hidden=args.hidden, n_proj=args.projections, use_head=args.head,
        lr=args.lr, ema_tau=args.ema_tau, sigreg_w=args.sigreg_w,
        var_w=args.var_w, cov_w=args.cov_w, gamma=args.gamma,
        grad_clip=args.grad_clip,
    )
    report["disclaimer"] = TOY_DISCLAIMER
    tag = args.mode + "_toy"
    md_body = TOY_DISCLAIMER + "\n\n" + _render_md(report)
    paths = write_reports(args.out_dir, "p6_sigreg", tag, report, md_body,
                          seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    main()
