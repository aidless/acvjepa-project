#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最小 JEPA 教学实验（NumPy 手写版，零基础可读）
=====================================================

科学目标：用【合成数据】隔离演示 4 个教学点（不是真实视觉 JEPA）：
  1. 观测 o_t 含不可预测噪声，真实潜状态 s_t 低维可预测；编码器 E 把高维观测压到低维嵌入。
  2. 动作条件的必要性：s_{t+1} = tanh(A s_t + B a_t + ε)；只看状态的预测器只能学动作分支平均，
     加入动作后才能准确预测。
  3. 训练坍塌：无 EMA、无正则时，预测可能输出常数/低秩（方差比≈0、有效秩低）；
     EMA 目标编码器 + VICReg 风格方差/协方差正则可缓解。
  4. 评估不能只看 cosine：同时报告 MSE、cosine、方差比、有效秩（participation ratio）、
     线性探针 R²、hit@5 检索。

变体（消融对照）：
  A          仅状态、无 EMA、无正则（坍塌对照）
  B          仅状态 + EMA
  C          状态+动作 + EMA
  D          状态+动作 + EMA + 方差/协方差正则（完整教学版）
  E_C_ho     C 变体在“动作留出”划分下（训练只见 3 个动作，测试第 4 个）
  E_D_ho     D 变体在“动作留出”划分下

重要声明：这是合成数据上的线性/小 MLP 玩具实验，不代表 I-JEPA / V-JEPA / LeJEPA 的真实规模结果，
也不证明 JEPA 对文本 Agent 有效。

运行：
  python3 minimal_jepa_numpy.py --seeds 5 --output jepa_toy_results.json
"""

import argparse
import json
import os
import numpy as np

# ============================================================
# 一、合成数据生成（所有随机量固定种子，保证可复现）
# ============================================================

def make_data(seed, n=4096, s_dim=4, a_dim=4, o_dim=32,
              o_noise=0.35, trans_noise=0.05):
    """生成成对序列样本 (o_t, o_{t+1}, s_t, s_{t+1}, a_t)。

    潜状态转移（教学公式）：
        s_{t+1} = tanh(A s_t + B a_t + ε),  ε ~ N(0, 0.05)
    观测（带噪高维投影）：
        o_t = s_t @ W_obs + η,              η ~ N(0, 0.35)
    动作 a_t：4 个离散动作的 one-hot。
    """
    rng = np.random.default_rng(seed)
    # A: 状态→状态转移矩阵；B: 动作→状态偏移矩阵；W_obs: 状态→观测投影矩阵
    A = rng.normal(0.0, 0.30, (s_dim, s_dim))
    B = rng.normal(0.0, 0.50, (a_dim, s_dim))
    W_obs = rng.normal(0.0, 1.0 / np.sqrt(s_dim), (s_dim, o_dim))

    s0 = rng.normal(0.0, 1.0, (n, s_dim))
    act_idx = rng.integers(0, a_dim, n)          # 动作类别 0..3
    a = np.eye(a_dim)[act_idx]                    # one-hot, shape (n, a_dim)

    eps = rng.normal(0.0, trans_noise, (n, s_dim))
    s1 = np.tanh(s0 @ A.T + a @ B.T + eps)       # 下一时刻潜状态

    o0 = s0 @ W_obs + o_noise * rng.normal(0.0, 1.0, (n, o_dim))
    o1 = s1 @ W_obs + o_noise * rng.normal(0.0, 1.0, (n, o_dim))

    return dict(o0=o0, o1=o1, s0=s0, s1=s1, a=a, act_idx=act_idx, A=A, B=B)


def split_random(data, seed, frac=0.8):
    """普通 80/20 随机划分。"""
    rng = np.random.default_rng(seed + 100)
    idx = rng.permutation(len(data["o0"]))
    k = int(frac * len(idx))
    return idx[:k], idx[k:]


def split_heldout_action(data, held=3):
    """动作留出划分：训练集只含动作 0/1/2，测试集只含未见动作 3。"""
    tr = np.where(data["act_idx"] != held)[0]
    te = np.where(data["act_idx"] == held)[0]
    return tr, te


# ============================================================
# 二、模型参数初始化（编码器 E + 预测器 P，全部 NumPy 数组）
# ============================================================

def init_params(rng, o_dim, z_dim, a_dim, hidden, use_action):
    """编码器 E: 线性 32→16 + tanh；预测器 P: [z_t, a_t] → 隐层 32 → 16。"""
    din = z_dim + (a_dim if use_action else 0)
    params = {
        # 编码器（online）
        "E_W": rng.normal(0.0, np.sqrt(2.0 / o_dim), (o_dim, z_dim)),
        "E_b": np.zeros(z_dim),
        # 预测器第一层（输入拼接 z 与动作）
        "P_W1": rng.normal(0.0, np.sqrt(2.0 / din), (din, hidden)),
        "P_b1": np.zeros(hidden),
        # 预测器第二层（隐层 → 预测嵌入）
        "P_W2": rng.normal(0.0, np.sqrt(2.0 / hidden), (hidden, z_dim)),
        "P_b2": np.zeros(z_dim),
    }
    return params


def encoder_forward(o, p):
    """E(o) = tanh(o W_E + b_E)，返回预激活与嵌入 z。"""
    pre = o @ p["E_W"] + p["E_b"]
    z = np.tanh(pre)
    return pre, z


def predictor_forward(x, p):
    """P(x): ReLU 隐层 + 线性输出；返回隐层预激活、隐层激活、输出预测。"""
    h_pre = x @ p["P_W1"] + p["P_b1"]
    h = np.maximum(h_pre, 0.0)                    # ReLU
    y = h @ p["P_W2"] + p["P_b2"]
    return h_pre, h, y


# ============================================================
# 三、手写 Adam 优化器（含全局梯度裁剪，保证数值稳定）
# ============================================================

class Adam:
    def __init__(self, params, lr=1e-3, clip=1.0):
        self.lr = lr
        self.clip = clip
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        # 全局范数裁剪：把所有梯度拼成一个整体范数后缩放
        gnorm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
        scale = min(1.0, self.clip / (gnorm + 1e-8))
        for k in params:
            g = grads[k] * scale
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1.0 - 0.9 ** self.t)
            vh = self.v[k] / (1.0 - 0.999 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


# ============================================================
# 四、VICReg 风格正则：方差 hinge + 协方差去相关（含解析梯度）
# ============================================================

def variance_covariance_reg(X, gamma, var_w, cov_w):
    """对一批嵌入 X (n, d) 计算方差正则与协方差正则及其梯度。

    方差正则（hinge）：每个维度标准差 std_j 低于阈值 γ 时施加惩罚，
        var_loss = (1/d) Σ_j max(0, γ - std_j)
    作用：防止某一维度坍缩为常数（维度方差→0）。

    协方差正则：压小协方差矩阵 off-diagonal 元素的平方和，促使各维度尽量去相关，
        cov_loss = 1/(d(d-1)) Σ_{i≠j} C_ij²
    作用：防止多个维度互相复制、整体嵌入低秩坍塌。

    返回：梯度 g、var_loss、cov_loss（已乘权重）。
    """
    n, d = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)        # 去均值

    var = (Xc ** 2).mean(axis=0)
    std = np.sqrt(var + 1e-8)
    active = std < gamma                          # 仅低于阈值的维度被惩罚

    # --- 方差损失与梯度 ---
    var_loss = np.maximum(0.0, gamma - std).mean()
    g_var = np.zeros_like(X)
    dv = np.where(active, -1.0, 0.0) / d
    g_var = (dv / std)[None, :] * Xc / n

    # --- 协方差损失与梯度 ---
    C = (Xc.T @ Xc) / n
    C_off = C.copy()
    np.fill_diagonal(C_off, 0.0)
    cov_loss = (C_off ** 2).sum() / (d * (d - 1))
    dC = 2.0 * C_off / (d * (d - 1))
    g_cov = (dC @ Xc.T).T / n

    # 中心化梯度需要减去批内均值（对齐 Xc 的定义）
    g = var_w * g_var + cov_w * g_cov
    g = g - g.mean(axis=0, keepdims=True)
    return g, var_w * var_loss, cov_w * cov_loss


# ============================================================
# 五、指标定义
# ============================================================

def cosine_matrix(A, B):
    """行向量余弦相似度矩阵。"""
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    return An @ Bn.T


def participation_ratio(Y):
    """有效秩（participation ratio）：pr = (Σλ)² / Σλ²，λ 为嵌入协方差特征值。

    坍塌时嵌入近似常数，协方差秩低，pr 接近 1；嵌入展开时 pr 接近维度数。
    """
    Xc = Y - Y.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / Y.shape[0]
    lam = np.linalg.eigvalsh(cov)
    lam = np.clip(lam, 0.0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum() + 1e-12)


def linear_probe_r2(Z, S, Z_te, S_te, alpha=1e-2):
    """线性 ridge 探针：用嵌入 Z 回归真实潜状态 S，报告测试集 R²（方差解释率）。

    注：真实潜状态是连续 4 维，因此探针质量用 R² 而不是分类准确率；
    R²=1 表示完美线性可恢复，≤0 表示不如预测均值。
    """
    d = Z.shape[1]
    A = Z.T @ Z + alpha * np.eye(d)
    B = Z.T @ S
    W = np.linalg.solve(A, B)
    pred_te = Z_te @ W
    resid = ((S_te - pred_te) ** 2).sum()
    base = ((S_te - S.mean(axis=0)) ** 2).sum()
    return float(1.0 - resid / (base + 1e-12))


def evaluate(data, tr, te, params, target_params, use_action, a_dim):
    """在测试集上计算全部指标。"""
    _, z0 = encoder_forward(data["o0"][te], params)
    _, z1t = encoder_forward(data["o1"][te], target_params)   # 目标嵌入（stop-grad）

    x = z0 if not use_action else np.concatenate([z0, data["a"][te]], axis=1)
    _, _, pred = predictor_forward(x, params)

    # 1) MSE：预测嵌入 vs 目标嵌入
    mse = float(((pred - z1t) ** 2).mean())
    # 2) 余弦相似度（成对）
    cos = float(np.diag(cosine_matrix(pred, z1t)).mean())
    # 3) 方差比 = 预测方差 / 目标方差（维度平均后取标量）
    var_pred = pred.var(axis=0).mean()
    var_tgt = z1t.var(axis=0).mean()
    var_ratio = float(var_pred / (var_tgt + 1e-12))
    # 4) 有效秩（对预测嵌入协方差）
    eff_rank = participation_ratio(pred)
    # 5) 线性探针 R²：训练嵌入 → 训练潜状态，测试嵌入 → 测试潜状态
    _, z0_tr = encoder_forward(data["o0"][tr], params)
    probe_r2 = linear_probe_r2(z0_tr, data["s0"][tr], z0, data["s0"][te])
    # 6) hit@5：候选库为测试目标嵌入，查询为预测嵌入，成对匹配是否进入 Top5
    sim = cosine_matrix(pred, z1t)
    order = np.argsort(-sim, axis=1)
    hit5 = float(np.mean([i in order[i, :5] for i in range(len(te))]))

    return {
        "mse": mse, "cosine": cos, "var_ratio": var_ratio,
        "eff_rank": eff_rank, "probe_r2": probe_r2, "hit@5": hit5,
    }


# ============================================================
# 六、单个变体训练 + 评估
# ============================================================

def run_variant(data, tr, te, cfg, variant_name):
    rng = np.random.default_rng(cfg["seed"] + 500)
    use_action = cfg["action"]
    use_ema = cfg["ema"]
    use_reg = cfg["reg"]
    z_dim, a_dim, o_dim, hidden = cfg["z_dim"], cfg["a_dim"], cfg["o_dim"], cfg["hidden"]

    params = init_params(rng, o_dim, z_dim, a_dim, hidden, use_action)
    target_params = {k: v.copy() for k, v in params.items()}   # 目标编码器初始副本
    opt = Adam(params, lr=cfg["lr"], clip=cfg["grad_clip"])

    tail_loss, tail_var, tail_cov = [], [], []
    for step in range(cfg["steps"]):
        bi = rng.choice(tr, size=cfg["batch"], replace=False)
        o0, o1 = data["o0"][bi], data["o1"][bi]
        a = data["a"][bi]

        # 前向：online 嵌入 z0；目标嵌入 z1t（目标编码器，不回传梯度）
        _, z0 = encoder_forward(o0, params)
        _, z1t = encoder_forward(o1, target_params)

        x = z0 if not use_action else np.concatenate([z0, a], axis=1)
        h_pre, h, pred = predictor_forward(x, params)

        # 主损失：预测嵌入与目标嵌入的 MSE（JEPA 核心：预测高维嵌入而非像素）
        n, dz = pred.shape
        mse_grad = 2.0 * (pred - z1t) / (n * dz)
        mse_loss = float(((pred - z1t) ** 2).mean())

        reg_g = np.zeros_like(z0)
        var_loss = cov_loss = 0.0
        if use_reg:
            reg_g, var_loss, cov_loss = variance_covariance_reg(
                z0, cfg["gamma"], cfg["var_w"], cfg["cov_w"])

        # --- 反向传播（解析梯度）：预测器 ---
        g = {k: np.zeros_like(v) for k, v in params.items()}
        g["P_W2"] = h.T @ mse_grad
        g["P_b2"] = mse_grad.sum(axis=0)
        dh = mse_grad @ params["P_W2"].T
        dh[h_pre <= 0] = 0.0                          # ReLU 反向
        g["P_W1"] = x.T @ dh
        g["P_b1"] = dh.sum(axis=0)
        dx = dh @ params["P_W1"].T

        dz = dx[:, :z_dim]
        # 正则梯度加回到 online 嵌入 z0（仅编码器路径）
        dz = dz + reg_g

        # --- 反向传播：编码器 ---
        d_pre = dz * (1.0 - z0 ** 2)                  # tanh 导数
        g["E_W"] = o0.T @ d_pre
        g["E_b"] = d_pre.sum(axis=0)

        opt.step(params, g)

        # EMA 更新目标编码器：θ_target ← τ·θ_target + (1-τ)·θ_online
        # EMA 让目标缓慢变化、作为稳定的预测靶子；目标始终 stop-gradient。
        if use_ema:
            tau = cfg["ema_tau"]
            target_params["E_W"] = tau * target_params["E_W"] + (1 - tau) * params["E_W"]
            target_params["E_b"] = tau * target_params["E_b"] + (1 - tau) * params["E_b"]
        else:
            target_params["E_W"] = params["E_W"].copy()
            target_params["E_b"] = params["E_b"].copy()

        if step >= cfg["steps"] - 20:                 # 记录训练末尾曲线
            tail_loss.append(mse_loss)
            tail_var.append(var_loss)
            tail_cov.append(cov_loss)

    metrics = evaluate(data, tr, te, params, target_params, use_action, a_dim)
    metrics["train_mse_tail"] = float(np.mean(tail_loss))
    metrics["train_var_loss_tail"] = float(np.mean(tail_var))
    metrics["train_cov_loss_tail"] = float(np.mean(tail_cov))
    return metrics


# ============================================================
# 七、变体定义与主流程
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


def main():
    ap = argparse.ArgumentParser(description="最小 JEPA NumPy 教学实验")
    ap.add_argument("--seeds", type=int, default=5, help="随机种子数量（种子从 11 起连续编号）")
    ap.add_argument("--seed-base", type=int, default=11)
    ap.add_argument("--output", type=str, default="jepa_toy_results.json")
    ap.add_argument("--steps", type=int, default=400, help="每个变体训练步数")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ema-tau", type=float, default=0.996, help="EMA 系数")
    ap.add_argument("--var-w", type=float, default=25.0, help="方差正则权重（VICReg 默认 25）")
    ap.add_argument("--cov-w", type=float, default=1.0, help="协方差正则权重（VICReg 默认 1）")
    ap.add_argument("--gamma", type=float, default=1.0, help="方差 hinge 阈值 γ")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    args = ap.parse_args()

    cfg = dict(
        seed=None, steps=args.steps, batch=args.batch, lr=args.lr,
        ema_tau=args.ema_tau, var_w=args.var_w, cov_w=args.cov_w, gamma=args.gamma,
        grad_clip=args.grad_clip, z_dim=16, a_dim=4, o_dim=32, hidden=32,
    )
    seeds = list(range(args.seed_base, args.seed_base + args.seeds))

    results = {"config": {k: v for k, v in cfg.items() if k != "seed"},
               "seeds": seeds, "variants": {}}

    print("=" * 100)
    print("最小 JEPA NumPy 教学实验 | 种子:", seeds, "| 步数:", args.steps,
          "| batch:", args.batch, "| lr:", args.lr)
    print("声明：合成数据玩具实验，不代表 I-JEPA / V-JEPA / LeJEPA 真实规模结果。")
    print("=" * 100)

    for vname, vcfg in VARIANTS:
        per_seed = {}
        for seed in seeds:
            cfg["seed"] = seed
            data = make_data(seed)
            if vcfg["split"] == "random":
                tr, te = split_random(data, seed)
            else:
                tr, te = split_heldout_action(data, held=3)
            m = run_variant(data, tr, te, {**cfg, **vcfg}, vname)
            per_seed[str(seed)] = m

        # 跨种子均值 / 标准差
        mean = {k: float(np.mean([per_seed[s][k] for s in per_seed])) for k in METRIC_KEYS}
        std = {k: float(np.std([per_seed[s][k] for s in per_seed])) for k in METRIC_KEYS}
        results["variants"][vname] = {"per_seed": per_seed, "mean": mean, "std": std}

        # 打印该变体均值行
        print(f"\n变体 {vname:10s} | 动作={'Y' if vcfg['action'] else 'N'} "
              f"| EMA={'Y' if vcfg['ema'] else 'N'} | 正则={'Y' if vcfg['reg'] else 'N'} "
              f"| 划分={vcfg['split']}")
        row = "  ".join(f"{k}={mean[k]:.4f}±{std[k]:.4f}" for k in METRIC_KEYS)
        print("  " + row)

    # 汇总表（均值 ± 标准差）
    print("\n" + "=" * 100)
    print("汇总表（跨种子均值 ± 标准差）")
    header = "变体".ljust(12) + "".join(k.rjust(16) for k in METRIC_KEYS)
    print(header)
    for vname, _ in VARIANTS:
        r = results["variants"][vname]
        line = vname.ljust(12)
        for k in METRIC_KEYS:
            line += f"{r['mean'][k]:.4f}±{r['std'][k]:.4f}".rjust(16)
        print(line)
    print("=" * 100)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已写入: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
