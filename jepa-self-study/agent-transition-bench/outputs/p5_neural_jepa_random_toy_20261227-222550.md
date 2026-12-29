【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p5_neural_jepa
- Config tag: random_toy
- Timestamp: 20261227-222550
- Seed: 45
- JSON artifact: `p5_neural_jepa_random_toy_20261227-222550.json`

---
【合成玩具实验】本报告由 atb 包内合成数据与手写 NumPy 小模型生成；不代表真实 I-JEPA / V-JEPA / LeJEPA 规模结果，不构成真实 Agent 世界模型训练，也不代表任何真实轨迹嵌入。指标仅用于验证离线训练管线、消融对照与基线行为。

## P5 最小 NumPy JEPA 玩具训练结果（合成）

- experiment_kind=`synthetic_toy_neural_jepa`  mode=`random`  seeds=[45, 46, 47]
- n_data=2048 s_dim=8 a_dim=4 o_dim=48 z_dim=12 hidden=32
- steps=400 batch=256 lr=0.001 ema_tau=0.996
- teacher_forced=not_applicable  closed_loop=False
- 语义：Self-supervised latent prediction: predictor outputs a target encoder embedding for the next observation; no action is selected by the model, no control signal is issued, and no closed-loop episode is executed.
- 训练耗时：2.1028 s

### 消融 2×2（跨 seed mean/std）

| Variant | Action | EMA | train_loss_tail | MSE | cosine | var_ratio | eff_rank | probe_r2 | hit@5 |
|---|:-:|:-:|---:|---:|---:|---:|---:|---:|---:|
| state_no_ema | N | N | 0.1950 | 0.2071 | 0.5851 | 0.5285 | 2.5831 | 0.6057 | 0.0902 |
| state_ema | N | Y | 0.2034 | 0.2139 | 0.5855 | 0.5120 | 2.9740 | 0.6250 | 0.1220 |
| action_no_ema | Y | N | 0.1533 | 0.1601 | 0.7003 | 0.6473 | 3.0924 | 0.6226 | 0.2106 |
| action_ema | Y | Y | 0.1641 | 0.1718 | 0.6845 | 0.6348 | 3.1291 | 0.6322 | 0.2252 |

### 指标口径

- **train_loss_tail**: mean MSE of the final 10% training steps.
- **MSE / cosine**: predictor embedding vs stop-gradient target embedding on the test split.
- **variance_ratio**: Var(pred) / Var(target); near 0 signals collapse toward a constant.
- **effective_rank**: participation ratio of the prediction embedding covariance.
- **linear_probe_r2**: ridge probe from encoder embedding to the true latent state, test R².
- **hit@5**: true next-state embedding appears in top-5 cosine candidates; bank = test target embeddings.

### 解读

- High-dim observations carry noise; the encoder compresses to a low-dim latent embedding.
- On the random split the action-conditioned predictor should reduce MSE and raise cosine versus the state-only variant.
- EMA keeps the target encoder as a slowly-moving, stable prediction target; the no-EMA variant tracks the online encoder step by step.
- Optional variance/covariance regularization defaults to weight 0; enable only with small weights for collapse checks.
- Held-out action degradation reflects one-hot coverage, not a failure of the latent representation.
