#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最小 JEPA PyTorch 教学对照版（与 minimal_jepa_numpy.py 逻辑一一对应）
================================================================================

【重要说明】
- 本文件未在本机运行（执行环境未安装 torch），仅作教学对照；
  安装依赖后即可运行：``pip install torch numpy``。
- NumPy 版是手写前向/反向 + 手写 Adam；本版用 PyTorch autograd 自动求导、
  ``torch.optim.Adam`` 优化器，其余数据生成、模型结构、损失、正则、指标、变体划分
  与 NumPy 版完全对应，便于读者对照“手写梯度”与“框架自动梯度”。

科学目标（同 NumPy 版，合成数据玩具实验，不是真实视觉 JEPA）：
  1. 高维带噪观测 → 低维可预测嵌入；
  2. 动作条件的必要性；
  3. 坍塌现象与 EMA / VICReg 风格正则的缓解作用；
  4. 多指标评估：MSE、cosine、方差比、有效秩、线性探针 R²、hit@5。

声明：这是合成数据上的线性/小 MLP 玩具实验，不代表 I-JEPA / V-JEPA / LeJEPA 的
真实规模结果，也不证明 JEPA 对文本 Agent 有效。
"""

import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 一、合成数据生成（与 NumPy 版一致；先在 NumPy 里造数，再转 Tensor）
# ============================================================

def make_data(seed, n=4096, s_dim=4, a_dim=4, o_dim=32,
              o_noise=0.35, trans_noise=0.05):
    rng = np.random.default_rng(seed)
    A = rng.normal(0.0, 0.30, (s_dim, s_dim))
    B = rng.normal(0.0, 0.50, (a_dim, s_dim))
    W_obs = rng.normal(0.0, 1.0 / np.sqrt(s_dim), (s_dim, o_dim))

    s0 = rng.normal(0.0, 1.0, (n, s_dim))
    act_idx = rng.integers(0, a_dim, n)
    a = np.eye(a_dim)[act_idx]

    eps = rng.normal(0.0, trans_noise, (n, s_dim))
    s1 = np.tanh(s0 @ A.T + a @ B.T + eps)
    o0 = s0 @ W_obs + o_noise * rng.normal(0.0, 1.0, (n, o_dim))
    o1 = s1 @ W_obs + o_noise * rng.normal(0.0, 1.0, (n, o_dim))

    t = lambda x: torch.from_numpy(x).float()
    return dict(o0=t(o0), o1=t(o1), s0=t(s0), s1=t(s1), a=t(a),
                act_idx=act_idx)


def split_random(n, seed, frac=0.8):
    rng = np.random.default_rng(seed + 100)
    idx = rng.permutation(n)
    k = int(frac * n)
    return idx[:k], idx[k:]


def split_heldout_action(act_idx, held=3):
    tr = np.where(act_idx != held)[0]
    te = np.where(act_idx == held)[0]
    return tr, te


# ============================================================
# 二、模型：编码器 E + 预测器 P（结构同 NumPy 版）
# ============================================================

class Encoder(nn.Module):
    """E: 线性 o(32) → z(16)，再接 tanh。"""

    def __init__(self, o_dim, z_dim):
        super().__init__()
        self.lin = nn.Linear(o_dim, z_dim)

    def forward(self, o):
        return torch.tanh(self.lin(o))


class Predictor(nn.Module):
    """P: [z, a] → ReLU(32) → y(16)。"""

    def __init__(self, din, hidden, z_dim):
        super().__init__()
        self.l1 = nn.Linear(din, hidden)
        self.l2 = nn.Linear(hidden, z_dim)

    def forward(self, x):
        return self.l2(F.relu(self.l1(x)))


# ============================================================
# 三、VICReg 风格正则：方差 hinge + 协方差去相关（公式同 NumPy 版）
# ============================================================

def variance_covariance_reg(x, gamma, var_w, cov_w):
    n, d = x.shape
    xc = x - x.mean(dim=0, keepdim=True)
    var = (xc ** 2).mean(dim=0)
    std = torch.sqrt(var + 1e-8)

    var_loss = torch.clamp(gamma - std, min=0.0).mean()
    cov = (xc.T @ xc) / n
    cov_off = cov - torch.diag(torch.diag(cov))
    cov_loss = (cov_off ** 2).sum() / (d * (d - 1))
    return var_w * var_loss, cov_w * cov_loss


# ============================================================
# 四、指标（定义与 NumPy 版一致；在 CPU 张量上计算）
# ============================================================

def cosine_matrix(a, b):
    an = F.normalize(a, dim=1)
    bn = F.normalize(b, dim=1)
    return an @ bn.T


def participation_ratio(y):
    xc = y - y.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc) / y.shape[0]
    lam = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    return float(lam.sum() ** 2 / (lam ** 2).sum() + 1e-12)


def linear_probe_r2(z, s, z_te, s_te, alpha=1e-2):
    d = z.shape[1]
    a = z.T @ z + alpha * torch.eye(d)
    b = z.T @ s
    w = torch.linalg.solve(a, b)
    pred_te = z_te @ w
    resid = ((s_te - pred_te) ** 2).sum()
    base = ((s_te - s.mean(dim=0)) ** 2).sum()
    return float(1.0 - resid / (base + 1e-12))


def evaluate(data, tr, te, encoder, target_encoder, predictor, use_action, a_dim):
    with torch.no_grad():
        z0 = encoder(data["o0"][te])
        z1t = target_encoder(data["o1"][te])
        x = z0 if not use_action else torch.cat([z0, data["a"][te]], dim=1)
        pred = predictor(x)

    mse = float(((pred - z1t) ** 2).mean())
    cos = float(torch.diag(cosine_matrix(pred, z1t)).mean())
    var_pred = float(pred.var(dim=0).mean())
    var_tgt = float(z1t.var(dim=0).mean())
    var_ratio = var_pred / (var_tgt + 1e-12)
    eff_rank = participation_ratio(pred)

    with torch.no_grad():
        z0_tr = encoder(data["o0"][tr])
    probe_r2 = linear_probe_r2(z0_tr, data["s0"][tr], z0, data["s0"][te])

    sim = cosine_matrix(pred, z1t)
    order = torch.argsort(-sim, dim=1)
    hit5 = float(np.mean([i in order[i, :5].tolist() for i in range(len(te))]))
    return {"mse": mse, "cosine": cos, "var_ratio": var_ratio,
            "eff_rank": eff_rank, "probe_r2": probe_r2, "hit@5": hit5}


# ============================================================
# 五、单个变体训练 + 评估
# ============================================================

VARIANTS = [
    ("A", dict(action=False, ema=False, reg=False, split="random")),
    ("B", dict(action=False, ema=True,  reg=False, split="random")),
    ("C", dict(action=True,  ema=True,  reg=False, split="random")),
    ("D", dict(action=True,  ema=True,  reg=True,  split="random")),
    ("E_C_ho", dict(action=True, ema=True, reg=False, split="heldout")),
    ("E_D_ho", dict(action=True, ema=True, reg=True,  split="heldout")),
]
METRIC_KEYS = ["mse", "cosine", "var_ratio", "eff_rank", "probe_r2", "hit@5"]


def run_variant(data, tr, te, cfg, predictor):
    torch.manual_seed(cfg["seed"] + 500)
    rng = np.random.default_rng(cfg["seed"])
    use_action, use_ema, use_reg = cfg["action"], cfg["ema"], cfg["reg"]

    encoder = Encoder(cfg["o_dim"], cfg["z_dim"])
    target_encoder = copy.deepcopy(encoder)       # EMA 目标编码器初始副本
    params = list(encoder.parameters()) + list(predictor.parameters())
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    # 注：NumPy 版做全局范数裁剪；PyTorch 版可用 torch.nn.utils.clip_grad_norm_ 等价实现。

    tail = []
    for _ in range(cfg["steps"]):
        bi = rng.choice(tr, size=cfg["batch"], replace=False)
        o0, o1, a = data["o0"][bi], data["o1"][bi], data["a"][bi]

        z0 = encoder(o0)
        z1t = target_encoder(o1)                  # 目标编码 stop-gradient（no_grad 语义）
        x = z0 if not use_action else torch.cat([z0, a], dim=1)
        pred = predictor(x)

        loss = F.mse_loss(pred, z1t)
        if use_reg:
            v_loss, c_loss = variance_covariance_reg(
                z0, cfg["gamma"], cfg["var_w"], cfg["cov_w"])
            loss = loss + v_loss + c_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
        opt.step()

        # EMA：θ_target ← τ θ_target + (1-τ) θ_online；目标始终不回传梯度
        if use_ema:
            tau = cfg["ema_tau"]
            for p_t, p_o in zip(target_encoder.parameters(), encoder.parameters()):
                p_t.data.mul_(tau).add_(p_o.data, alpha=1 - tau)
        else:
            target_encoder.load_state_dict(encoder.state_dict())

        tail.append(float(loss))

    metrics = evaluate(data, tr, te, encoder, target_encoder, predictor,
                       use_action, cfg["a_dim"])
    metrics["train_loss_tail"] = float(np.mean(tail[-20:]))
    return metrics


def main():
    ap = argparse.ArgumentParser(description="最小 JEPA PyTorch 教学对照版（本机未运行）")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-base", type=int, default=11)
    ap.add_argument("--output", type=str, default="jepa_toy_results_pytorch.json")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ema-tau", type=float, default=0.996)
    ap.add_argument("--var-w", type=float, default=25.0)
    ap.add_argument("--cov-w", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    args = ap.parse_args()

    cfg = dict(steps=args.steps, batch=args.batch, lr=args.lr, ema_tau=args.ema_tau,
               var_w=args.var_w, cov_w=args.cov_w, gamma=args.gamma,
               grad_clip=args.grad_clip, z_dim=16, a_dim=4, o_dim=32, hidden=32)
    seeds = list(range(args.seed_base, args.seed_base + args.seeds))
    results = {"config": cfg, "seeds": seeds, "variants": {}}

    for vname, vcfg in VARIANTS:
        per_seed = {}
        for seed in seeds:
            cfg["seed"] = seed
            data = make_data(seed)
            if vcfg["split"] == "random":
                tr, te = split_random(len(data["o0"]), seed)
            else:
                tr, te = split_heldout_action(data["act_idx"], held=3)
            din = cfg["z_dim"] + (cfg["a_dim"] if vcfg["action"] else 0)
            predictor = Predictor(din, cfg["hidden"], cfg["z_dim"])
            per_seed[str(seed)] = run_variant(data, tr, te, {**cfg, **vcfg}, predictor)

        mean = {k: float(np.mean([per_seed[s][k] for s in per_seed])) for k in METRIC_KEYS}
        std = {k: float(np.std([per_seed[s][k] for s in per_seed])) for k in METRIC_KEYS}
        results["variants"][vname] = {"per_seed": per_seed, "mean": mean, "std": std}
        print(vname, mean)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
