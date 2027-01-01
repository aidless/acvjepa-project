【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p5_neural_jepa
- Config tag: held_out_action_toy
- Timestamp: 20261227-230405
- Seed: 45
- JSON artifact: `p5_neural_jepa_held_out_action_toy_20261227-230405.json`

---
【合成玩具实验】本报告由 atb 包内合成数据与手写 NumPy 小模型生成；不代表真实 I-JEPA / V-JEPA / LeJEPA 规模结果，不构成真实 Agent 世界模型训练，也不代表任何真实轨迹嵌入。指标仅用于验证离线训练管线、消融对照与基线行为。

## P5 最小 NumPy JEPA 玩具训练结果（合成）

- experiment_kind=`synthetic_toy_neural_jepa`  mode=`held_out_action`  seeds=[45, 46, 47]
- n_data=2048 s_dim=8 a_dim=4 o_dim=48 z_dim=12 hidden=32
- steps=400 batch=256 lr=0.001 ema_tau=0.996
- teacher_forced=not_applicable  closed_loop=False
- 语义：Self-supervised latent prediction: predictor outputs a target encoder embedding for the next observation; no action is selected by the model, no control signal is issued, and no closed-loop episode is executed.
- 训练耗时：1.6434 s

### 消融 2×2（跨 seed mean/std）

| Variant | Action | EMA | train_loss_tail | MSE | cosine | var_ratio | eff_rank | probe_r2 | hit@5 |
|---|:-:|:-:|---:|---:|---:|---:|---:|---:|---:|
| state_no_ema | N | N | 0.1884 | 0.2600 | 0.4581 | 0.5140 | 2.7448 | 0.5933 | 0.0744 |
| state_ema | N | Y | 0.1916 | 0.2764 | 0.4601 | 0.5210 | 2.9832 | 0.6125 | 0.0885 |
| action_no_ema | Y | N | 0.1487 | 0.2631 | 0.4850 | 0.5106 | 2.6363 | 0.5957 | 0.0785 |
| action_ema | Y | Y | 0.1598 | 0.2801 | 0.4701 | 0.4958 | 3.0673 | 0.6207 | 0.0885 |

### 指标口径

- **train_loss_tail**: mean MSE of the final 10% training steps.
- **MSE / cosine**: predictor embedding vs stop-gradient target embedding on the test split.
- **variance_ratio**: Var(pred) / Var(target); near 0 signals collapse toward a constant.
- **effective_rank**: participation ratio of the prediction embedding covariance.
- **linear_probe_r2**: ridge probe from encoder embedding to the true latent state, test R².
- **hit@5**: true next-state embedding appears in top-5 cosine candidates; bank = test target embeddings.

### 动作留出边界

- Held-out action: the unseen action's one-hot row is all-zero at test time (train-only vocabulary). The model cannot invent the unseen action's transition effect; lower cosine / higher MSE on this split is an action-coverage boundary, NOT a JEPA-wide failure. The latent state representation itself may still probe well.

### 解读

- High-dim observations carry noise; the encoder compresses to a low-dim latent embedding.
- On the random split the action-conditioned predictor should reduce MSE and raise cosine versus the state-only variant.
- EMA keeps the target encoder as a slowly-moving, stable prediction target; the no-EMA variant tracks the online encoder step by step.
- Optional variance/covariance regularization defaults to weight 0; enable only with small weights for collapse checks.
- Held-out action degradation reflects one-hot coverage, not a failure of the latent representation.
