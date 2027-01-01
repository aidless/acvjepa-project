"""P5: minimal NumPy JEPA toy training (encoder E, EMA target encoder E_t,
action-conditioned predictor P).

Synthetic toy experiment only. The data carry a high-dimensional noisy
observation and a low-dimensional predictable latent state with discrete
one-hot actions. A small MLP encoder and predictor are trained with
hand-written forward/backward and a NumPy Adam. The target encoder is
EMA-updated from the online parameters and receives no gradient (stop-gradient:
target arrays are detached copies; target parameters are never passed to the
optimizer or appear in the gradient dict).

Ablation grid (2 x 2): action conditioning on/off x EMA on/off.

Reported metrics: ``train_loss_tail``, ``mse``, ``cosine``, ``variance_ratio``,
``effective_rank``, ``linear_probe_r2``, ``hit_at_5``.

Compliance: this is a synthetic toy on random projections; it does NOT train a
real I-JEPA / V-JEPA / LeJEPA, does NOT represent a real Agent world model, and
does NOT execute a closed loop. NumPy + Python standard library only; offline;
``closed_loop=false``; teacher forcing is not applicable to this self-supervised
latent prediction task.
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
from .reporting import write_reports, SYNTHETIC_DISCLAIMER, fmt

TOY_DISCLAIMER = (
    "【合成玩具实验】本报告由 atb 包内合成数据与手写 NumPy 小模型生成；"
    "不代表真实 I-JEPA / V-JEPA / LeJEPA 规模结果，不构成真实 Agent 世界模型训练，"
    "也不代表任何真实轨迹嵌入。指标仅用于验证离线训练管线、消融对照与基线行为。"
)

METRIC_KEYS = [
    "train_loss_tail", "mse", "cosine", "var_ratio",
    "eff_rank", "probe_r2", "hit_at_5",
]

VARIANTS = [
    ("state_no_ema", {"action": False, "ema": False}),
    ("state_ema", {"action": False, "ema": True}),
    ("action_no_ema", {"action": True, "ema": False}),
    ("action_ema", {"action": True, "ema": True}),
]


# --------------------------------------------------------------------------- #
# Synthetic data: high-dim noisy observation, low-dim predictable latent state
# --------------------------------------------------------------------------- #

def make_jepa_data(
    seed: int,
    n: int = 2048,
    s_dim: int = 8,
    a_dim: int = 4,
    o_dim: int = 48,
    o_noise: float = 0.35,
    trans_noise: float = 0.05,
) -> dict[str, np.ndarray]:
    """Generate paired samples ``(o_t, o_{t+1}, s_t, s_{t+1}, a_t)``.

    Latent transition: ``s_{t+1} = tanh(A s_t + B a_t + eps)``.
    Observation: ``o_t = s_t W_obs + eta`` (high-dim noisy projection).
    Actions are discrete one-hot vectors.
    """
    rng = np.random.default_rng(seed)
    A = rng.normal(0.0, 0.30, (s_dim, s_dim))
    B = rng.normal(0.0, 0.50, (a_dim, s_dim))
    W_obs = rng.normal(0.0, 1.0 / np.sqrt(s_dim), (s_dim, o_dim))

    s0 = rng.normal(0.0, 1.0, (n, s_dim))
    act_idx = rng.integers(0, a_dim, n)
    a = np.eye(a_dim)[act_idx]

    eps = rng.normal(0.0, trans_noise, (n, s_dim))
    s1 = np.tanh(s0 @ A.T + a @ B + eps)

    o0 = s0 @ W_obs + o_noise * rng.normal(0.0, 1.0, (n, o_dim))
    o1 = s1 @ W_obs + o_noise * rng.normal(0.0, 1.0, (n, o_dim))

    return {
        "o0": o0, "o1": o1, "s0": s0, "s1": s1,
        "a": a, "act_idx": act_idx, "A": A, "B": B, "W_obs": W_obs,
    }


def split_random(data: dict[str, np.ndarray], seed: int, frac: float = 0.8
                 ) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 100)
    idx = rng.permutation(len(data["o0"]))
    k = int(frac * len(idx))
    return idx[:k], idx[k:]


def split_heldout_action(data: dict[str, np.ndarray], held: int
                         ) -> tuple[np.ndarray, np.ndarray]:
    train = np.where(data["act_idx"] != held)[0]
    test = np.where(data["act_idx"] == held)[0]
    return train, test


def encode_actions(act_idx: np.ndarray, seen: set[int], a_dim: int) -> np.ndarray:
    """One-hot action encoding with a train-only vocabulary.

    Categories absent from training map to an all-zero row (same coverage
    boundary as ``baselines.encode_action_feature``): the encoder has no
    representation for an unseen action and cannot recover its effect.
    """
    out = np.zeros((len(act_idx), a_dim))
    for i, ai in enumerate(act_idx):
        if int(ai) in seen:
            out[i, int(ai)] = 1.0
    return out


# --------------------------------------------------------------------------- #
# Parameters, forward passes, EMA, Adam
# --------------------------------------------------------------------------- #

def _init_params(rng: np.random.Generator, o_dim: int, z_dim: int, a_dim: int,
                 hidden: int, use_action: bool) -> dict[str, np.ndarray]:
    din = z_dim + (a_dim if use_action else 0)
    return {
        "E_W": rng.normal(0.0, np.sqrt(2.0 / o_dim), (o_dim, z_dim)),
        "E_b": np.zeros(z_dim),
        "P_W1": rng.normal(0.0, np.sqrt(2.0 / din), (din, hidden)),
        "P_b1": np.zeros(hidden),
        "P_W2": rng.normal(0.0, np.sqrt(2.0 / hidden), (hidden, z_dim)),
        "P_b2": np.zeros(z_dim),
    }


def _init_target(params: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Target encoder: detached copies of the online encoder weights only."""
    return {"E_W": params["E_W"].copy(), "E_b": params["E_b"].copy()}


def _ema_update(target: dict[str, np.ndarray], online: dict[str, np.ndarray],
                tau: float) -> None:
    """``theta_target <- tau * theta_target + (1 - tau) * theta_online``."""
    target["E_W"] = tau * target["E_W"] + (1.0 - tau) * online["E_W"]
    target["E_b"] = tau * target["E_b"] + (1.0 - tau) * online["E_b"]


def _encoder(o: np.ndarray, p: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    pre = o @ p["E_W"] + p["E_b"]
    return pre, np.tanh(pre)


def _predictor(x: np.ndarray, p: dict[str, np.ndarray]
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h_pre = x @ p["P_W1"] + p["P_b1"]
    h = np.maximum(h_pre, 0.0)
    y = h @ p["P_W2"] + p["P_b2"]
    return h_pre, h, y


class _Adam:
    """Hand-written Adam with global gradient norm clipping (NumPy only)."""

    def __init__(self, params: dict[str, np.ndarray], lr: float, clip: float):
        self.lr = lr
        self.clip = clip
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        gnorm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
        scale = min(1.0, self.clip / (gnorm + 1e-8))
        for k in params:
            g = grads[k] * scale
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1.0 - 0.9 ** self.t)
            vh = self.v[k] / (1.0 - 0.999 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


# --------------------------------------------------------------------------- #
# Optional VICReg-style variance / covariance regularization (default weight 0)
# --------------------------------------------------------------------------- #

def _var_cov_reg(x: np.ndarray, gamma: float, var_w: float, cov_w: float
                 ) -> tuple[np.ndarray, float, float]:
    n, d = x.shape
    xc = x - x.mean(axis=0, keepdims=True)
    var = (xc ** 2).mean(axis=0)
    std = np.sqrt(var + 1e-8)
    active = std < gamma

    var_loss = float(np.maximum(0.0, gamma - std).mean())
    dv = np.where(active, -1.0, 0.0) / d
    g_var = (dv / std)[None, :] * xc / n

    C = (xc.T @ xc) / n
    C_off = C.copy()
    np.fill_diagonal(C_off, 0.0)
    cov_loss = float((C_off ** 2).sum() / (d * (d - 1)))
    dC = 2.0 * C_off / (d * (d - 1))
    g_cov = (dC @ xc.T).T / n

    g = var_w * g_var + cov_w * g_cov
    g = g - g.mean(axis=0, keepdims=True)
    return g, var_w * var_loss, cov_w * cov_loss


# --------------------------------------------------------------------------- #
# Evaluation metrics
# --------------------------------------------------------------------------- #

def participation_ratio(y: np.ndarray) -> float:
    """Effective rank (participation ratio) of the embedding covariance."""
    xc = y - y.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / y.shape[0]
    lam = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    denom = (lam ** 2).sum()
    if denom <= 1e-12:
        return float("nan")
    return float(lam.sum() ** 2 / denom)


def linear_probe_r2(z_train: np.ndarray, s_train: np.ndarray,
                    z_test: np.ndarray, s_test: np.ndarray, alpha: float = 1e-2) -> float:
    d = z_train.shape[1]
    A = z_train.T @ z_train + alpha * np.eye(d)
    B = z_train.T @ s_train
    W = np.linalg.solve(A, B)
    pred = z_test @ W
    resid = float(((s_test - pred) ** 2).sum())
    base = float(((s_test - s_train.mean(axis=0)) ** 2).sum())
    return float(1.0 - resid / (base + 1e-12))


def _evaluate(data: dict[str, np.ndarray], tr: np.ndarray, te: np.ndarray,
              params: dict[str, np.ndarray], target: dict[str, np.ndarray],
              use_action: bool, a_te: np.ndarray, a_dim: int) -> dict[str, float]:
    _, z0_te = _encoder(data["o0"][te], params)
    _, z1t_te = _encoder(data["o1"][te], target)

    x_te = z0_te if not use_action else np.concatenate([z0_te, a_te], axis=1)
    _, _, pred = _predictor(x_te, params)

    mse_val = metrics.mse(pred, z1t_te)
    cos_val = metrics.cosine_mean(pred, z1t_te)
    var_ratio = metrics.variance_ratio(pred, z1t_te)
    eff_rank = participation_ratio(pred)

    _, z0_tr = _encoder(data["o0"][tr], params)
    probe_r2 = linear_probe_r2(z0_tr, data["s0"][tr], z0_te, data["s0"][te])

    true_index = np.arange(len(te))
    hit5 = metrics.hit_at_k(pred, z1t_te, true_index, k=5)

    return {
        "mse": mse_val,
        "cosine": cos_val,
        "var_ratio": var_ratio,
        "eff_rank": eff_rank,
        "probe_r2": probe_r2,
        "hit_at_5": hit5,
    }


# --------------------------------------------------------------------------- #
# One variant, one seed
# --------------------------------------------------------------------------- #

def run_variant(data: dict[str, np.ndarray], tr: np.ndarray, te: np.ndarray,
                cfg: dict[str, Any], variant: str) -> dict[str, Any]:
    use_action = cfg["action"]
    use_ema = cfg["ema"]
    z_dim, a_dim = cfg["z_dim"], cfg["a_dim"]

    rng = np.random.default_rng(cfg["seed"] + 500)
    params = _init_params(rng, cfg["o_dim"], z_dim, a_dim, cfg["hidden"], use_action)
    target = _init_target(params)  # stop-gradient copies; never optimized
    opt = _Adam(params, lr=cfg["lr"], clip=cfg["grad_clip"])

    seen = set(int(x) for x in data["act_idx"][tr].tolist())
    a_all = encode_actions(data["act_idx"], seen, a_dim)
    a_tr, a_te = a_all[tr], a_all[te]

    losses: list[float] = []
    for step in range(cfg["steps"]):
        bi = rng.choice(tr, size=cfg["batch"], replace=False)
        o0, o1 = data["o0"][bi], data["o1"][bi]
        a_b = a_all[bi]

        _, z0 = _encoder(o0, params)
        _, z1t = _encoder(o1, target)  # target: detached, no gradient path

        x = z0 if not use_action else np.concatenate([z0, a_b], axis=1)
        h_pre, h, pred = _predictor(x, params)

        n, dz = pred.shape
        mse_grad = 2.0 * (pred - z1t) / (n * dz)
        mse_loss = float(((pred - z1t) ** 2).mean())
        losses.append(mse_loss)

        reg_g = np.zeros_like(z0)
        if cfg["var_w"] > 0.0 or cfg["cov_w"] > 0.0:
            reg_g, _, _ = _var_cov_reg(z0, cfg["gamma"], cfg["var_w"], cfg["cov_w"])

        grads: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in params.items()}
        grads["P_W2"] = h.T @ mse_grad
        grads["P_b2"] = mse_grad.sum(axis=0)
        dh = mse_grad @ params["P_W2"].T
        dh[h_pre <= 0] = 0.0
        grads["P_W1"] = x.T @ dh
        grads["P_b1"] = dh.sum(axis=0)
        dx = dh @ params["P_W1"].T
        dz = dx[:, :z_dim] + reg_g
        d_pre = dz * (1.0 - z0 ** 2)
        grads["E_W"] = o0.T @ d_pre
        grads["E_b"] = d_pre.sum(axis=0)

        # Optimizer updates online parameters only; target is excluded by design.
        opt.step(params, grads)

        if use_ema:
            _ema_update(target, params, cfg["ema_tau"])
        else:
            target["E_W"] = params["E_W"].copy()
            target["E_b"] = params["E_b"].copy()

    tail = losses[-max(1, cfg["steps"] // 10):]
    head = losses[:max(1, cfg["steps"] // 10)]

    metrics_out = _evaluate(data, tr, te, params, target, use_action, a_te, a_dim)
    metrics_out["train_loss_tail"] = float(np.mean(tail))
    metrics_out["train_loss_head"] = float(np.mean(head))
    return {"seed": cfg["seed"], "variant": variant, "metrics": metrics_out,
            "target_keys": sorted(target.keys()), "online_keys": sorted(params.keys())}


# --------------------------------------------------------------------------- #
# Aggregation and report
# --------------------------------------------------------------------------- #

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


def run_p5(mode: str, seeds: int, seed_base: int, steps: int, batch: int,
           n_data: int, s_dim: int, a_dim: int, o_dim: int, z_dim: int,
           hidden: int, lr: float, ema_tau: float, var_w: float, cov_w: float,
           gamma: float, grad_clip: float) -> dict[str, Any]:
    started = time.perf_counter()
    seeds_list = list(range(seed_base, seed_base + seeds))
    held = a_dim - 1

    base_cfg = {
        "steps": steps, "batch": batch, "o_dim": o_dim, "z_dim": z_dim,
        "s_dim": s_dim, "a_dim": a_dim, "hidden": hidden, "lr": lr,
        "ema_tau": ema_tau, "var_w": var_w, "cov_w": cov_w, "gamma": gamma,
        "grad_clip": grad_clip,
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
            "Held-out action: the unseen action's one-hot row is all-zero at test "
            "time (train-only vocabulary). The model cannot invent the unseen "
            "action's transition effect; lower cosine / higher MSE on this split "
            "is an action-coverage boundary, NOT a JEPA-wide failure. The "
            "latent state representation itself may still probe well."
        )

    return {
        "config": {
            "package_version": __version__,
            "mode": mode,
            "seeds": seeds_list,
            "n_data": n_data,
            "s_dim": s_dim, "a_dim": a_dim, "o_dim": o_dim, "z_dim": z_dim,
            "hidden": hidden, "steps": steps, "batch": batch, "lr": lr,
            "ema_tau": ema_tau, "var_w": var_w, "cov_w": cov_w, "gamma": gamma,
            "grad_clip": grad_clip,
            "teacher_forced": "not_applicable",
            "closed_loop": False,
            "experiment_kind": "synthetic_toy_neural_jepa",
            "semantics": ("Self-supervised latent prediction: predictor outputs a "
                          "target encoder embedding for the next observation; no action "
                          "is selected by the model, no control signal is issued, and no "
                          "closed-loop episode is executed."),
            "elapsed_seconds": round(elapsed, 4),
        },
        "aggregate": aggregate,
        "per_seed": per_variant,
        "boundary_note": boundary_note,
        "interpretation": [
            "High-dim observations carry noise; the encoder compresses to a low-dim latent embedding.",
            "On the random split the action-conditioned predictor should reduce MSE and raise cosine versus the state-only variant.",
            "EMA keeps the target encoder as a slowly-moving, stable prediction target; the no-EMA variant tracks the online encoder step by step.",
            "Optional variance/covariance regularization defaults to weight 0; enable only with small weights for collapse checks.",
            "Held-out action degradation reflects one-hot coverage, not a failure of the latent representation.",
        ],
        "disclaimer": TOY_DISCLAIMER,
    }


# --------------------------------------------------------------------------- #
# Markdown rendering and CLI
# --------------------------------------------------------------------------- #

def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        "## P5 最小 NumPy JEPA 玩具训练结果（合成）", "",
        f"- experiment_kind=`{cfg['experiment_kind']}`  mode=`{cfg['mode']}`  seeds={cfg['seeds']}",
        f"- n_data={cfg['n_data']} s_dim={cfg['s_dim']} a_dim={cfg['a_dim']} "
        f"o_dim={cfg['o_dim']} z_dim={cfg['z_dim']} hidden={cfg['hidden']}",
        f"- steps={cfg['steps']} batch={cfg['batch']} lr={cfg['lr']} ema_tau={cfg['ema_tau']}",
        f"- teacher_forced={cfg['teacher_forced']}  closed_loop={cfg['closed_loop']}",
        f"- 语义：{cfg['semantics']}",
        f"- 训练耗时：{cfg['elapsed_seconds']} s",
        "",
        "### 消融 2×2（跨 seed mean/std）", "",
        "| Variant | Action | EMA | train_loss_tail | MSE | cosine | var_ratio | eff_rank | probe_r2 | hit@5 |",
        "|---|:-:|:-:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, block in report["aggregate"].items():
        m = block["mean"]
        vcfg = block["config"]
        row = [
            variant,
            "Y" if vcfg["action"] else "N",
            "Y" if vcfg["ema"] else "N",
            fmt(m["train_loss_tail"]["mean"]),
            fmt(m["mse"]["mean"]),
            fmt(m["cosine"]["mean"]),
            fmt(m["var_ratio"]["mean"]),
            fmt(m["eff_rank"]["mean"]),
            fmt(m["probe_r2"]["mean"]),
            fmt(m["hit_at_5"]["mean"]),
        ]
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "### 指标口径", "",
              "- **train_loss_tail**: mean MSE of the final 10% training steps.",
              "- **MSE / cosine**: predictor embedding vs stop-gradient target embedding on the test split.",
              "- **variance_ratio**: Var(pred) / Var(target); near 0 signals collapse toward a constant.",
              "- **effective_rank**: participation ratio of the prediction embedding covariance.",
              "- **linear_probe_r2**: ridge probe from encoder embedding to the true latent state, test R².",
              "- **hit@5**: true next-state embedding appears in top-5 cosine candidates; bank = test target embeddings.",
              ""]
    if report["boundary_note"]:
        lines += ["### 动作留出边界", "", f"- {report['boundary_note']}", ""]
    lines += ["### 解读", ""]
    for note in report["interpretation"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P5 minimal NumPy JEPA toy training (NumPy only)")
    p.add_argument("--mode", choices=["random", "held_out_action"], default="random")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--seed-base", type=int, default=45)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--n-data", type=int, default=2048)
    p.add_argument("--s-dim", type=int, default=8)
    p.add_argument("--actions", type=int, default=4)
    p.add_argument("--o-dim", type=int, default=48)
    p.add_argument("--z-dim", type=int, default=12)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ema-tau", type=float, default=0.996)
    p.add_argument("--var-w", type=float, default=0.0)
    p.add_argument("--cov-w", type=float, default=0.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_p5(
        mode=args.mode, seeds=args.seeds, seed_base=args.seed_base,
        steps=args.steps, batch=args.batch, n_data=args.n_data,
        s_dim=args.s_dim, a_dim=args.actions, o_dim=args.o_dim, z_dim=args.z_dim,
        hidden=args.hidden, lr=args.lr, ema_tau=args.ema_tau,
        var_w=args.var_w, cov_w=args.cov_w, gamma=args.gamma,
        grad_clip=args.grad_clip,
    )
    report["disclaimer"] = TOY_DISCLAIMER
    tag = args.mode + "_toy"
    md_body = TOY_DISCLAIMER + "\n\n" + _render_md(report)
    paths = write_reports(args.out_dir, "p5_neural_jepa", tag, report,
                          md_body, seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    main()
