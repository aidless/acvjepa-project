"""P10: representation-learning test-time training under dynamics shift.

Extends P9/P9b with the observation setting. A fixed random projection maps
the latent state to a noisy observation ``o_t = s_t W_obs + noise``; the model
does not see the true latent state. On source transitions a P5-style JEPA toy
(encoder E, EMA target encoder E_t, action-conditioned predictor P) is trained
to predict the target embedding of the next observation. At test time only the
predictor's last layer (readout) is adapted online using the observed target
embedding of the next observation (prequential: predict, then observe/update).

The fair observation-space baseline is a direct MLP that maps
``[o_t, action onehot] -> o_{t+1}`` and performs the same prequential TTT. A
ridge decoder from the frozen source target embedding to the next observation
is fit on source rows only; P10 predictions are decoded with it and compared
with the direct baseline on the same target rows and trajectory groups.

Synthetic toy only; not a real JEPA encoder, not real observations, not a
real Agent stream, not closed-loop. NumPy + standard library only.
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
from . import p5_neural_jepa as p5
from . import p9_ttt_shift as p9
from . import p9b_neural_ttt as p9b
from .reporting import write_reports, fmt

TOY_DISCLAIMER = (
    "【合成玩具实验】本报告由 atb 包内合成动力学、随机观测投影、NumPy 手写小 encoder/predictor "
    "与 Ridge 解码器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，"
    "也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、对照设计与统计口径。"
)

LATENT_METHODS = ("rep_frozen", "rep_readout_ttt", "rep_predictor_ttt")
OBS_METHODS = ("rep_frozen", "rep_readout_ttt", "rep_predictor_ttt",
               "direct_obs_frozen", "direct_obs_ttt")
PAIR_KEYS = (
    "rep_readout_ttt_minus_rep_frozen_latent",
    "rep_predictor_ttt_minus_rep_frozen_latent",
    "rep_readout_ttt_minus_rep_frozen_obs",
    "rep_predictor_ttt_minus_rep_frozen_obs",
    "direct_obs_ttt_minus_direct_obs_frozen",
    "rep_readout_ttt_minus_direct_obs_ttt",
    "rep_predictor_ttt_minus_direct_obs_ttt",
)


def _flatten(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(parts, axis=0)


def _extract_actions(x_features: np.ndarray, dim: int, n_actions: int) -> np.ndarray:
    """Recover the integer action id from P9's feature layout [state, onehot, 1]."""
    block = x_features[:, dim : dim + n_actions]
    return np.argmax(block, axis=1).astype(np.int64)


def _action_onehot(a_idx: np.ndarray, n_actions: int) -> np.ndarray:
    return np.eye(n_actions, dtype=np.float64)[a_idx]


def build_observations(seed: int, cfg: dict[str, Any]) -> dict[str, Any]:
    """Build P9 stream plus fixed-projection noisy observations.

    Uses a separate RNG for observations so P9/P9b's latent streams are
    unchanged for the same seed/config.
    """
    base = p9b.build_seed_data(seed, cfg)
    dim, o_dim = cfg["dim"], cfg["o_dim"]
    obs_rng = np.random.default_rng(seed + 9000)
    W_obs = obs_rng.normal(0.0, 1.0 / np.sqrt(dim), (dim, o_dim))

    def _obs(states: np.ndarray) -> np.ndarray:
        noise = obs_rng.normal(0.0, cfg["obs_noise"], (len(states), o_dim))
        return states @ W_obs + noise

    def _pack(x_list: list[np.ndarray], y_list: list[np.ndarray]):
        o0_list, o1_list, a_list = [], [], []
        for X, Y in zip(x_list, y_list):
            s0 = X[:, :dim]
            s1 = Y
            a = _extract_actions(X, dim, cfg["n_actions"])
            o0_list.append(_obs(s0))
            o1_list.append(_obs(s1))
            a_list.append(_action_onehot(a, cfg["n_actions"]))
        return o0_list, o1_list, a_list

    tr_o0, tr_o1, tr_a = _pack(base["source_train_X_by_env"], base["source_train_Y_by_env"])
    ev_o0, ev_o1, ev_a = _pack(base["source_eval_X_by_env"], base["source_eval_Y_by_env"])
    t_o0_list, t_o1_list, t_a_list = _pack([base["X"]], [base["Y"]])
    t_o0, t_o1, t_a = t_o0_list[0], t_o1_list[0], t_a_list[0]

    return {
        "base": base,
        "W_obs": W_obs,
        "source_train_o0": _flatten(tr_o0),
        "source_train_o1": _flatten(tr_o1),
        "source_train_a": _flatten(tr_a),
        "source_eval_o0": _flatten(ev_o0),
        "source_eval_o1": _flatten(ev_o1),
        "source_eval_a": _flatten(ev_a),
        "target_o0": t_o0,
        "target_o1": t_o1,
        "target_a": t_a,
        "groups": base["groups"],
        "source_train_states": np.concatenate([X[:, :dim] for X in base["source_train_X_by_env"]]),
        "source_train_next_states": np.concatenate(base["source_train_Y_by_env"]),
        "source_eval_states": np.concatenate([X[:, :dim] for X in base["source_eval_X_by_env"]]),
    }


def train_representation(
    o0: np.ndarray,
    o1: np.ndarray,
    a: np.ndarray,
    seed: int,
    o_dim: int,
    z_dim: int,
    n_actions: int,
    hidden: int,
    steps: int,
    batch: int,
    lr: float,
    ema_tau: float,
    grad_clip: float,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 500)
    params = p5._init_params(rng, o_dim, z_dim, n_actions, hidden, True)
    target = p5._init_target(params)
    opt = p5._Adam(params, lr=lr, clip=grad_clip)
    n = len(o0)
    b = max(1, min(batch, n))
    losses: list[float] = []
    for _ in range(steps):
        idx = rng.choice(n, size=b, replace=False)
        o0b, o1b, ab = o0[idx], o1[idx], a[idx]
        _, z0 = p5._encoder(o0b, params)
        _, z1t = p5._encoder(o1b, target)
        x = np.concatenate([z0, ab], axis=1)
        h_pre, h, pred = p5._predictor(x, params)
        n_b, dz = pred.shape
        mse_grad = 2.0 * (pred - z1t) / (n_b * dz)
        losses.append(float(((pred - z1t) ** 2).mean()))

        grads = {k: np.zeros_like(v) for k, v in params.items()}
        grads["P_W2"] = h.T @ mse_grad
        grads["P_b2"] = mse_grad.sum(axis=0)
        dh = mse_grad @ params["P_W2"].T
        dh[h_pre <= 0] = 0.0
        grads["P_W1"] = x.T @ dh
        grads["P_b1"] = dh.sum(axis=0)
        dx = dh @ params["P_W1"].T
        dz0 = dx[:, :z_dim]
        d_pre = dz0 * (1.0 - z0 ** 2)
        grads["E_W"] = o0b.T @ d_pre
        grads["E_b"] = d_pre.sum(axis=0)

        opt.step(params, grads)
        p5._ema_update(target, params, ema_tau)

    return {
        "params": params,
        "target": target,
        "loss_tail": float(np.mean(losses[-max(1, steps // 10):])),
        "loss_head": float(np.mean(losses[:max(1, steps // 10)])),
    }


def fit_ridge_decoder(z: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge map ``[z, 1] -> y``; returns (z_dim+1, y_dim)."""
    acc = p9.RidgeAccumulator(z.shape[1] + 1)
    acc.add(np.concatenate([z, np.ones((len(z), 1))], axis=1), y)
    return acc.theta(alpha)


def decode(theta: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.concatenate([z, np.ones((len(z), 1))], axis=1) @ theta


def predictor_forward_readout(
    params: dict[str, np.ndarray],
    w2: np.ndarray,
    b2: np.ndarray,
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    h_pre = x @ params["P_W1"] + params["P_b1"]
    h = np.maximum(h_pre, 0.0)
    return h @ w2 + b2, h


def prequential_readout_ttt(
    params: dict[str, np.ndarray],
    target_enc: dict[str, np.ndarray],
    o0: np.ndarray,
    o1: np.ndarray,
    a: np.ndarray,
    lr: float,
    grad_clip: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict each target embedding first, then update only P's readout."""
    w2 = params["P_W2"].copy()
    b2 = params["P_b2"].copy()
    opt = p5._Adam({"P_W2": w2, "P_b2": b2}, lr=lr, clip=grad_clip)
    n = len(o0)
    z_dim = w2.shape[1]
    pred = np.empty((n, z_dim), dtype=np.float64)
    err = np.empty(n, dtype=np.float64)
    for i in range(n):
        _, z0 = p5._encoder(o0[i : i + 1], params)
        _, z1t = p5._encoder(o1[i : i + 1], target_enc)
        x = np.concatenate([z0, a[i : i + 1]], axis=1)
        p, h = predictor_forward_readout(params, w2, b2, x)
        pred[i] = p[0]
        err[i] = float(np.mean((p[0] - z1t[0]) ** 2))
        d_out = 2.0 * (p - z1t) / z_dim
        grads = {"P_W2": h.T @ d_out, "P_b2": d_out.sum(axis=0)}
        opt.step({"P_W2": w2, "P_b2": b2}, grads)
    return pred, err, w2, b2


def prequential_readout_ttt_obs(
    params: dict[str, np.ndarray],
    target_enc: dict[str, np.ndarray],
    theta_obs: np.ndarray,
    o0: np.ndarray,
    o1: np.ndarray,
    a: np.ndarray,
    lr: float,
    grad_clip: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict first, then update only P's readout using observation MSE.

    Same prequential protocol as ``prequential_readout_ttt`` but the gradient
    is taken through the source-fit ridge decoder ``D``:
    L = mean((D(pred_z) - o1)^2) instead of the latent MSE to E_t(o1).
    The returned ``err`` is still the latent MSE for diagnostics.
    """
    w2 = params["P_W2"].copy()
    b2 = params["P_b2"].copy()
    opt = p5._Adam({"P_W2": w2, "P_b2": b2}, lr=lr, clip=grad_clip)
    n = len(o0)
    z_dim = w2.shape[1]
    theta_z = theta_obs[:-1]
    theta_b = theta_obs[-1]
    pred = np.empty((n, z_dim), dtype=np.float64)
    err = np.empty(n, dtype=np.float64)
    o_dim = o1.shape[1]
    for i in range(n):
        _, z0 = p5._encoder(o0[i : i + 1], params)
        _, z1t = p5._encoder(o1[i : i + 1], target_enc)
        x = np.concatenate([z0, a[i : i + 1]], axis=1)
        p, h = predictor_forward_readout(params, w2, b2, x)
        pred[i] = p[0]
        err[i] = float(np.mean((p[0] - z1t[0]) ** 2))
        pred_o = p @ theta_z + theta_b
        d_obs = 2.0 * (pred_o - o1[i : i + 1]) / o_dim
        d_out = d_obs @ theta_z.T
        grads = {"P_W2": h.T @ d_out, "P_b2": d_out.sum(axis=0)}
        opt.step({"P_W2": w2, "P_b2": b2}, grads)
    return pred, err, w2, b2


def prequential_predictor_ttt(
    params: dict[str, np.ndarray],
    target_enc: dict[str, np.ndarray],
    o0: np.ndarray,
    o1: np.ndarray,
    a: np.ndarray,
    lr: float,
    grad_clip: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Prequential TTT of the whole predictor (encoder stays frozen)."""
    p = {k: params[k].copy() for k in ("P_W1", "P_b1", "P_W2", "P_b2")}
    opt = p5._Adam(p, lr=lr, clip=grad_clip)
    n = len(o0)
    z_dim = params["P_W2"].shape[1]
    pred = np.empty((n, z_dim), dtype=np.float64)
    err = np.empty(n, dtype=np.float64)
    for i in range(n):
        _, z0 = p5._encoder(o0[i : i + 1], params)
        _, z1t = p5._encoder(o1[i : i + 1], target_enc)
        x = np.concatenate([z0, a[i : i + 1]], axis=1)
        h_pre = x @ p["P_W1"] + p["P_b1"]
        h = np.maximum(h_pre, 0.0)
        y = h @ p["P_W2"] + p["P_b2"]
        pred[i] = y[0]
        err[i] = float(np.mean((y[0] - z1t[0]) ** 2))
        d_out = 2.0 * (y - z1t) / z_dim
        dh = d_out @ p["P_W2"].T
        dh[h_pre <= 0] = 0.0
        grads = {
            "P_W2": h.T @ d_out,
            "P_b2": d_out.sum(axis=0),
            "P_W1": x.T @ dh,
            "P_b1": dh.sum(axis=0),
        }
        opt.step(p, grads)
    return pred, err


def prequential_encoder_predictor_ttt(
    params: dict[str, np.ndarray],
    target_enc: dict[str, np.ndarray],
    o0: np.ndarray,
    o1: np.ndarray,
    a: np.ndarray,
    lr: float,
    grad_clip: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Prequential TTT of the online encoder AND the whole predictor.

    The target encoder stays frozen. This is the single-factor extension of
    P10's predictor-TTT arm: the online encoder E is also updated on the
    target stream (predict first, then take the latent-MSE gradient through
    the predictor into E). No target labels beyond the current observation
    are used.
    """
    p = {k: params[k].copy()
         for k in ("E_W", "E_b", "P_W1", "P_b1", "P_W2", "P_b2")}
    opt = p5._Adam(p, lr=lr, clip=grad_clip)
    n = len(o0)
    z_dim = params["P_W2"].shape[1]
    pred = np.empty((n, z_dim), dtype=np.float64)
    err = np.empty(n, dtype=np.float64)
    for i in range(n):
        o0i = o0[i : i + 1]
        pre0, z0 = p5._encoder(o0i, p)
        _, z1t = p5._encoder(o1[i : i + 1], target_enc)
        x = np.concatenate([z0, a[i : i + 1]], axis=1)
        h_pre, h, y = p5._predictor(x, p)
        pred[i] = y[0]
        err[i] = float(np.mean((y[0] - z1t[0]) ** 2))
        mse_grad = 2.0 * (y - z1t) / z_dim
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        grads["P_W2"] = h.T @ mse_grad
        grads["P_b2"] = mse_grad.sum(axis=0)
        dh = mse_grad @ p["P_W2"].T
        dh[h_pre <= 0] = 0.0
        grads["P_W1"] = x.T @ dh
        grads["P_b1"] = dh.sum(axis=0)
        dx = dh @ p["P_W1"].T
        dz0 = dx[:, :z_dim]
        d_pre = dz0 * (1.0 - z0 ** 2)
        grads["E_W"] = o0i.T @ d_pre
        grads["E_b"] = d_pre.sum(axis=0)
        opt.step(p, grads)
    return pred, err


def _tail_metrics(err: np.ndarray, pred: np.ndarray, target: np.ndarray,
                  tail: slice) -> dict[str, float]:
    return {
        "mse": float(np.mean(err)),
        "mse_tail": float(np.mean(err[tail])),
        "cosine": metrics.cosine_mean(pred, target),
        "cosine_tail": metrics.cosine_mean(pred[tail], target[tail]),
    }


def run_seed(seed: int, cfg: dict[str, Any]) -> dict[str, Any]:
    data = build_observations(seed, cfg)
    o0_tr, o1_tr, a_tr = data["source_train_o0"], data["source_train_o1"], data["source_train_a"]
    o0_ev, o1_ev = data["source_eval_o0"], data["source_eval_o1"]
    o0_t, o1_t, a_t = data["target_o0"], data["target_o1"], data["target_a"]
    groups = data["groups"]
    tail = slice(int(cfg["warmup"]), len(o0_t))

    # --- representation model: source training (JEPA-style latent prediction) ---
    rep = train_representation(
        o0_tr, o1_tr, a_tr, seed, cfg["o_dim"], cfg["z_dim"], cfg["n_actions"],
        cfg["rep_hidden"], cfg["rep_steps"], cfg["rep_batch"], cfg["rep_lr"],
        cfg["ema_tau"], cfg["grad_clip"],
    )
    params, target_enc = rep["params"], rep["target"]

    # Source diagnostics: latent prediction and linear probe of true latent state.
    _, z0_tr = p5._encoder(o0_tr, params)
    _, z0_ev = p5._encoder(o0_ev, params)
    _, z1t_ev = p5._encoder(o1_ev, target_enc)
    x_ev = np.concatenate([z0_ev, data["source_eval_a"]], axis=1)
    pred_ev_lat = p5._predictor(x_ev, params)[2]
    source_eval_latent_mse = float(np.mean((pred_ev_lat - z1t_ev) ** 2))
    probe_r2 = p5.linear_probe_r2(
        z0_tr, data["source_train_states"], z0_ev, data["source_eval_states"], alpha=1e-2
    )

    # Ridge decoder: source target embedding -> next observation (source only).
    _, z1t_tr = p5._encoder(o1_tr, target_enc)
    theta_obs = fit_ridge_decoder(z1t_tr, o1_tr, cfg["decoder_alpha"])
    source_eval_decode_mse = float(
        np.mean((decode(theta_obs, z1t_ev) - o1_ev) ** 2)
    )

    # --- P10 frozen + readout TTT on the target stream ---
    _, z0_t = p5._encoder(o0_t, params)
    _, z1t_t = p5._encoder(o1_t, target_enc)
    x_t = np.concatenate([z0_t, a_t], axis=1)
    pred_rep_frozen = p5._predictor(x_t, params)[2]
    err_rep_frozen_lat = p9._row_mse(pred_rep_frozen, z1t_t)

    readout_loss = cfg.get("readout_loss", "latent")
    if readout_loss == "obs":
        pred_rep_ttt, err_rep_ttt_lat, _, _ = prequential_readout_ttt_obs(
            params, target_enc, theta_obs, o0_t, o1_t, a_t,
            cfg["rep_ttt_lr"], cfg["grad_clip"]
        )
    elif readout_loss == "latent":
        pred_rep_ttt, err_rep_ttt_lat, _, _ = prequential_readout_ttt(
            params, target_enc, o0_t, o1_t, a_t, cfg["rep_ttt_lr"],
            cfg["grad_clip"]
        )
    else:
        raise ValueError(f"unknown readout_loss: {readout_loss!r}")
    pred_rep_full, err_rep_full_lat = prequential_predictor_ttt(
        params, target_enc, o0_t, o1_t, a_t, cfg["rep_ttt_lr"], cfg["grad_clip"]
    )
    pred_rep_enc = None
    err_rep_enc_obs = None
    if cfg.get("encoder_ttt", False):
        pred_rep_enc, _err_rep_enc_lat = prequential_encoder_predictor_ttt(
            params, target_enc, o0_t, o1_t, a_t,
            cfg["rep_ttt_lr"], cfg["grad_clip"],
        )

    obs_from_rep_frozen = decode(theta_obs, pred_rep_frozen)
    obs_from_rep_ttt = decode(theta_obs, pred_rep_ttt)
    obs_from_rep_full = decode(theta_obs, pred_rep_full)
    err_rep_frozen_obs = p9._row_mse(obs_from_rep_frozen, o1_t)
    err_rep_ttt_obs = p9._row_mse(obs_from_rep_ttt, o1_t)
    err_rep_full_obs = p9._row_mse(obs_from_rep_full, o1_t)
    if pred_rep_enc is not None:
        err_rep_enc_obs = p9._row_mse(decode(theta_obs, pred_rep_enc), o1_t)

    # --- direct observation MLP baseline ---
    x_obs_tr = np.concatenate([o0_tr, a_tr], axis=1)
    direct_params, _ = p9b.train_mlp_source(
        x_obs_tr, o1_tr, seed + 7000, cfg["direct_hidden"],
        cfg["direct_steps"], cfg["direct_batch"], cfg["direct_lr"],
        cfg["grad_clip"],
    )
    x_obs_t = np.concatenate([o0_t, a_t], axis=1)
    pred_direct_frozen, _ = p9b.mlp_forward(direct_params, x_obs_t)
    err_direct_frozen = p9._row_mse(pred_direct_frozen, o1_t)
    pred_direct_ttt, err_direct_ttt, _ = p9b.mlp_prequential(
        direct_params, x_obs_t, o1_t, cfg["direct_ttt_lr"], cfg["grad_clip"]
    )

    one_lat = {
        "rep_frozen": _tail_metrics(err_rep_frozen_lat, pred_rep_frozen, z1t_t, tail),
        "rep_readout_ttt": _tail_metrics(err_rep_ttt_lat, pred_rep_ttt, z1t_t, tail),
        "rep_predictor_ttt": _tail_metrics(err_rep_full_lat, pred_rep_full, z1t_t, tail),
    }
    one_obs = {
        "rep_frozen": _tail_metrics(err_rep_frozen_obs, obs_from_rep_frozen, o1_t, tail),
        "rep_readout_ttt": _tail_metrics(err_rep_ttt_obs, obs_from_rep_ttt, o1_t, tail),
        "rep_predictor_ttt": _tail_metrics(err_rep_full_obs, obs_from_rep_full, o1_t, tail),
        "direct_obs_frozen": _tail_metrics(err_direct_frozen, pred_direct_frozen, o1_t, tail),
        "direct_obs_ttt": _tail_metrics(err_direct_ttt, pred_direct_ttt, o1_t, tail),
    }
    if pred_rep_enc is not None:
        obs_from_rep_enc = decode(theta_obs, pred_rep_enc)
        one_obs["rep_encoder_ttt"] = _tail_metrics(
            err_rep_enc_obs, obs_from_rep_enc, o1_t, tail)
        _, z1t_t_for_enc = p5._encoder(o1_t, target_enc)
        one_lat["rep_encoder_ttt"] = _tail_metrics(
            _err_rep_enc_lat, pred_rep_enc, z1t_t_for_enc, tail)

    boot = int(cfg["bootstrap"])
    paired = {
        "rep_readout_ttt_minus_rep_frozen_latent": metrics.bootstrap_mean_diff(
            err_rep_ttt_lat[tail], err_rep_frozen_lat[tail], groups[tail],
            boot, seed + 301),
        "rep_predictor_ttt_minus_rep_frozen_latent": metrics.bootstrap_mean_diff(
            err_rep_full_lat[tail], err_rep_frozen_lat[tail], groups[tail],
            boot, seed + 305),
        "rep_readout_ttt_minus_rep_frozen_obs": metrics.bootstrap_mean_diff(
            err_rep_ttt_obs[tail], err_rep_frozen_obs[tail], groups[tail],
            boot, seed + 302),
        "rep_predictor_ttt_minus_rep_frozen_obs": metrics.bootstrap_mean_diff(
            err_rep_full_obs[tail], err_rep_frozen_obs[tail], groups[tail],
            boot, seed + 306),
        "direct_obs_ttt_minus_direct_obs_frozen": metrics.bootstrap_mean_diff(
            err_direct_ttt[tail], err_direct_frozen[tail], groups[tail],
            boot, seed + 303),
        "rep_readout_ttt_minus_direct_obs_ttt": metrics.bootstrap_mean_diff(
            err_rep_ttt_obs[tail], err_direct_ttt[tail], groups[tail],
            boot, seed + 304),
        "rep_predictor_ttt_minus_direct_obs_ttt": metrics.bootstrap_mean_diff(
            err_rep_full_obs[tail], err_direct_ttt[tail], groups[tail],
            boot, seed + 307),
    }
    if pred_rep_enc is not None:
        paired["rep_encoder_ttt_minus_rep_frozen_obs"] = metrics.bootstrap_mean_diff(
            err_rep_enc_obs[tail], err_rep_frozen_obs[tail], groups[tail],
            boot, seed + 310)
        paired["rep_encoder_ttt_minus_rep_predictor_ttt_obs"] = metrics.bootstrap_mean_diff(
            err_rep_enc_obs[tail], err_rep_full_obs[tail], groups[tail],
            boot, seed + 311)
        paired["rep_encoder_ttt_minus_direct_obs_ttt"] = metrics.bootstrap_mean_diff(
            err_rep_enc_obs[tail], err_direct_ttt[tail], groups[tail],
            boot, seed + 312)

    return {
        "seed": seed,
        "n_source_rows": int(len(o0_tr)),
        "n_target_rows": int(len(o0_t)),
        "source_diagnostics": {
            "source_eval_latent_mse": source_eval_latent_mse,
            "source_eval_decode_mse": source_eval_decode_mse,
            "probe_r2": float(probe_r2),
            "rep_loss_tail": rep["loss_tail"],
            "rep_loss_head": rep["loss_head"],
        },
        "one_step_latent": one_lat,
        "one_step_obs": one_obs,
        "paired": paired,
    }


def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def aggregate_seeds(per_seed: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    agg: dict[str, Any] = {"one_step_latent": {}, "one_step_obs": {}, "paired": {},
                           "source_diagnostics": {}}
    for method in LATENT_METHODS:
        agg["one_step_latent"][method] = {
            k: _mean_std([r["one_step_latent"][method][k] for r in per_seed])
            for k in ("mse", "mse_tail", "cosine", "cosine_tail")
        }
    for method in OBS_METHODS:
        agg["one_step_obs"][method] = {
            k: _mean_std([r["one_step_obs"][method][k] for r in per_seed])
            for k in ("mse", "mse_tail", "cosine", "cosine_tail")
        }
    for key in PAIR_KEYS:
        agg["paired"][key] = {
            "diff": _mean_std([r["paired"][key]["diff"] for r in per_seed]),
            "n_seeds_ci95_high_below_zero": int(
                sum(1 for r in per_seed if r["paired"][key]["ci95_high"] < 0)
            ),
            "n_seeds": len(per_seed),
        }
    for key in ("source_eval_latent_mse", "source_eval_decode_mse",
                "probe_r2", "rep_loss_tail", "rep_loss_head"):
        agg["source_diagnostics"][key] = _mean_std(
            [r["source_diagnostics"][key] for r in per_seed]
        )
    agg["counts"] = {
        "n_source_rows": per_seed[0]["n_source_rows"],
        "n_target_rows": per_seed[0]["n_target_rows"],
    }
    return agg


def run_p10(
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
    block_size: int,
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
    readout_loss: str = "latent",
    encoder_ttt: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    cfg: dict[str, Any] = {
        "dim": dim, "n_actions": n_actions, "source_envs": source_envs,
        "source_n": source_n, "source_eval_n": 100, "source_var": source_var,
        "shift": shift, "trajectories": trajectories, "horizon": horizon,
        "warmup": warmup, "eval_trajectories": eval_trajectories,
        "ridge_alpha": ridge_alpha, "noise": noise, "bootstrap": bootstrap,
        "block_size": block_size, "rollout_horizon": 4,
        "o_dim": o_dim, "obs_noise": obs_noise, "z_dim": z_dim,
        "rep_hidden": rep_hidden, "rep_steps": rep_steps, "rep_batch": rep_batch,
        "rep_lr": rep_lr, "ema_tau": ema_tau, "rep_ttt_lr": rep_ttt_lr,
        "direct_hidden": direct_hidden, "direct_steps": direct_steps,
        "direct_batch": direct_batch, "direct_lr": direct_lr,
        "direct_ttt_lr": direct_ttt_lr, "grad_clip": grad_clip,
        "decoder_alpha": decoder_alpha,
        "readout_loss": readout_loss,
        "encoder_ttt": bool(encoder_ttt),
    }
    seeds_list = list(range(seed_base, seed_base + seeds))
    per_seed = [run_seed(s, cfg) for s in seeds_list]
    agg = aggregate_seeds(per_seed, cfg)
    elapsed = time.perf_counter() - started

    if shift == source_var:
        boundary_note = (
            "In-distribution control: shift == source_var, so target dynamics "
            "are drawn like a source environment. The target environment is "
            "still a new environment; TTT adapts to it. Interpret the "
            "observation-space comparison with this control in mind."
        )
    else:
        boundary_note = (
            "Dynamics shift: the target action-effect table is drawn with scale "
            "`shift`; observations are noisy fixed projections of latent states. "
            "The encoder and target encoder are frozen from source training; "
            "the primary arm adapts only the predictor readout online; a "
            "secondary arm adapts the whole predictor. The direct "
            "observation MLP is a fair observation-space baseline and also does "
            "prequential TTT."
        )

    return {
        "config": {
            "package_version": __version__,
            "seeds": seeds_list,
            **cfg,
            "experiment_kind": "synthetic_dynamics_shift_representation_ttt",
            "closed_loop": False,
            "semantics": (
                "Offline synthetic transition prediction from noisy observations. "
                "P10 encoder/target encoder are trained on source latent "
                "prediction; target TTT updates the predictor readout (primary) "
                "or the whole predictor (secondary) against the frozen target "
                "encoder's next-observation embedding. "
                "A ridge decoder maps embeddings to observations for the common "
                "observation-space metric. No reward, no action selection, no "
                "execution."
                + (
                    " Readout loss: observation space through the source-fit decoder."
                    if readout_loss == "obs"
                    else ""
                )
            ),
            "elapsed_seconds": round(elapsed, 4),
        },
        "aggregate": agg,
        "per_seed": per_seed,
        "boundary_note": boundary_note,
        "interpretation": [
            "P10 predicts in a learned latent space from noisy observations; its predictions are decoded back to observation space with a source-only ridge decoder for comparison with the direct observation MLP.",
            "The primary arm adapts only the predictor readout on the target stream; the secondary arm adapts the whole predictor; the encoder and target encoder stay frozen from source training.",
            "The direct observation MLP predicts next observations directly and adapts all its weights prequentially; it is the fair observation-space baseline.",
            "The primary comparison is rep_readout_ttt minus direct_obs_ttt on post-warmup observation MSE; a negative paired CI supports the representation approach in this toy.",
            "If the rep-minus-direct difference is positive with CI above zero, the representation bottleneck/readout-only TTT does not beat the direct observation MLP in this toy; report that negative result rather than hiding it.",
            "The shift == source_var control does not guarantee TTT improvement: single-row online updates on noisy observations can drift or hurt; the control is reported as-is.",
            "All numbers are synthetic toy results; no statement about real Agent environments or real JEPA models.",
        ],
        "disclaimer": TOY_DISCLAIMER,
    }


def _render_md(report: dict[str, Any]) -> str:
    cfg = report["config"]
    agg = report["aggregate"]
    lines = [
        "## P10 表征学习版 TTT：观测→编码器→readout 适配（合成）", "",
        f"- seeds={len(cfg['seeds'])}  seed_base={cfg['seeds'][0]}  dim={cfg['dim']}  "
        f"n_actions={cfg['n_actions']}  o_dim={cfg['o_dim']}  obs_noise={cfg['obs_noise']}",
        f"- source: {cfg['source_envs']} envs × {cfg['source_n']} train / 100 eval; "
        f"target stream {cfg['trajectories']}×{cfg['horizon']}  warmup={cfg['warmup']}",
        f"- P10: z_dim={cfg['z_dim']}  hidden={cfg['rep_hidden']}  steps={cfg['rep_steps']}  "
        f"batch={cfg['rep_batch']}  lr={cfg['rep_lr']}  ema_tau={cfg['ema_tau']}  ttt_lr={cfg['rep_ttt_lr']}",
        f"- direct obs MLP: hidden={cfg['direct_hidden']}  steps={cfg['direct_steps']}  "
        f"batch={cfg['direct_batch']}  lr={cfg['direct_lr']}  ttt_lr={cfg['direct_ttt_lr']}",
        f"- decoder_alpha={cfg['decoder_alpha']}  shift={cfg['shift']}",
        "",
        "### 潜在空间（frozen 目标编码器）", "",
        "| Method | MSE full | MSE tail | cosine full | cosine tail |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in LATENT_METHODS:
        m = agg["one_step_latent"][method]
        lines.append(
            f"| {method} | {fmt(m['mse']['mean'])} ± {fmt(m['mse']['std'])} | "
            f"{fmt(m['mse_tail']['mean'])} ± {fmt(m['mse_tail']['std'])} | "
            f"{fmt(m['cosine']['mean'])} | {fmt(m['cosine_tail']['mean'])} |"
        )
    lines += ["", "### 观测空间（ridge 解码后 vs 直接观测 MLP）", "",
              "| Method | MSE full | MSE tail | cosine full | cosine tail |",
              "|---|---:|---:|---:|---:|"]
    for method in OBS_METHODS:
        m = agg["one_step_obs"][method]
        lines.append(
            f"| {method} | {fmt(m['mse']['mean'])} ± {fmt(m['mse']['std'])} | "
            f"{fmt(m['mse_tail']['mean'])} ± {fmt(m['mse_tail']['std'])} | "
            f"{fmt(m['cosine']['mean'])} | {fmt(m['cosine_tail']['mean'])} |"
        )
    lines += ["", "### 配对 bootstrap（tail 平方误差差，按轨迹组）", "",
              "| comparison | diff mean | diff std | seeds CI95 upper<0 |",
              "|---|---:|---:|---:|"]
    for key in PAIR_KEYS:
        p = agg["paired"][key]
        lines.append(
            f"| {key} | {fmt(p['diff']['mean'])} | {fmt(p['diff']['std'])} | "
            f"{p['n_seeds_ci95_high_below_zero']}/{p['n_seeds']} |"
        )
    lines += ["", "### 源诊断", "",
              "| diagnostic | mean | std |", "|---|---:|---:|"]
    for key in ("source_eval_latent_mse", "source_eval_decode_mse", "probe_r2",
                "rep_loss_tail", "rep_loss_head"):
        d = agg["source_diagnostics"][key]
        lines.append(f"| {key} | {fmt(d['mean'])} | {fmt(d['std'])} |")
    lines += ["", "### 边界", "", f"- {report['boundary_note']}", "", "### 解读", ""]
    for note in report["interpretation"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P10 representation-learning TTT (NumPy only)")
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
    p.add_argument("--block-size", type=int, default=25)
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
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_p10(
        seeds=args.seeds, seed_base=args.seed_base, dim=args.dim,
        n_actions=args.actions, source_envs=args.source_envs,
        source_n=args.source_n, source_var=args.source_var, shift=args.shift,
        trajectories=args.trajectories, horizon=args.horizon,
        warmup=args.warmup, eval_trajectories=args.eval_trajectories,
        ridge_alpha=args.ridge_alpha, noise=args.noise,
        bootstrap=args.bootstrap, block_size=args.block_size,
        o_dim=args.o_dim, obs_noise=args.obs_noise, z_dim=args.z_dim,
        rep_hidden=args.rep_hidden, rep_steps=args.rep_steps,
        rep_batch=args.rep_batch, rep_lr=args.rep_lr, ema_tau=args.ema_tau,
        rep_ttt_lr=args.rep_ttt_lr, direct_hidden=args.direct_hidden,
        direct_steps=args.direct_steps, direct_batch=args.direct_batch,
        direct_lr=args.direct_lr, direct_ttt_lr=args.direct_ttt_lr,
        grad_clip=args.grad_clip, decoder_alpha=args.decoder_alpha,
    )
    tag = f"shift{args.shift:g}"
    md_body = TOY_DISCLAIMER + "\n\n" + _render_md(report)
    paths = write_reports(args.out_dir, "p10_rep_ttt", tag, report,
                          md_body, seed=args.seed_base)
    print(json.dumps({"json": str(paths["json"]), "md": str(paths["md"]),
                      "config": report["config"]}, ensure_ascii=False, indent=8))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
