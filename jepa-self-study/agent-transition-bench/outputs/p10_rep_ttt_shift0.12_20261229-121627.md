【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p10_rep_ttt
- Config tag: shift0.12
- Timestamp: 20261229-121627
- Seed: 42
- JSON artifact: `p10_rep_ttt_shift0.12_20261229-121627.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、随机观测投影、NumPy 手写小 encoder/predictor 与 Ridge 解码器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、对照设计与统计口径。

## P10 表征学习版 TTT：观测→编码器→readout 适配（合成）

- seeds=5  seed_base=42  dim=8  n_actions=5  o_dim=32  obs_noise=0.1
- source: 4 envs × 150 train / 100 eval; target stream 40×20  warmup=20
- P10: z_dim=8  hidden=32  steps=400  batch=64  lr=0.005  ema_tau=0.99  ttt_lr=0.01
- direct obs MLP: hidden=32  steps=400  batch=64  lr=0.02  ttt_lr=0.01
- decoder_alpha=0.01  shift=0.12

### 潜在空间（frozen 目标编码器）

| Method | MSE full | MSE tail | cosine full | cosine tail |
|---|---:|---:|---:|---:|
| rep_frozen | 0.0247 ± 0.0016 | 0.0247 ± 0.0016 | 0.8184 | 0.8186 |
| rep_readout_ttt | 0.0248 ± 0.0017 | 0.0247 ± 0.0017 | 0.8293 | 0.8307 |
| rep_predictor_ttt | 0.0248 ± 0.0018 | 0.0246 ± 0.0018 | 0.8317 | 0.8337 |

### 观测空间（ridge 解码后 vs 直接观测 MLP）

| Method | MSE full | MSE tail | cosine full | cosine tail |
|---|---:|---:|---:|---:|
| rep_frozen | 0.0940 ± 0.0182 | 0.0938 ± 0.0181 | 0.7664 | 0.7664 |
| rep_readout_ttt | 0.0970 ± 0.0213 | 0.0965 ± 0.0207 | 0.7714 | 0.7724 |
| rep_predictor_ttt | 0.0992 ± 0.0222 | 0.0984 ± 0.0215 | 0.7680 | 0.7694 |
| direct_obs_frozen | 0.0282 ± 0.0027 | 0.0282 ± 0.0027 | 0.9316 | 0.9313 |
| direct_obs_ttt | 0.0361 ± 0.0029 | 0.0357 ± 0.0029 | 0.9215 | 0.9220 |

### 配对 bootstrap（tail 平方误差差，按轨迹组）

| comparison | diff mean | diff std | seeds CI95 upper<0 |
|---|---:|---:|---:|
| rep_readout_ttt_minus_rep_frozen_latent | -0.0000 | 0.0021 | 1/5 |
| rep_predictor_ttt_minus_rep_frozen_latent | -0.0001 | 0.0021 | 1/5 |
| rep_readout_ttt_minus_rep_frozen_obs | 0.0027 | 0.0070 | 1/5 |
| rep_predictor_ttt_minus_rep_frozen_obs | 0.0046 | 0.0076 | 1/5 |
| direct_obs_ttt_minus_direct_obs_frozen | 0.0075 | 0.0045 | 0/5 |
| rep_readout_ttt_minus_direct_obs_ttt | 0.0608 | 0.0190 | 0/5 |
| rep_predictor_ttt_minus_direct_obs_ttt | 0.0627 | 0.0198 | 0/5 |

### 源诊断

| diagnostic | mean | std |
|---|---:|---:|
| source_eval_latent_mse | 0.0253 | 0.0016 |
| source_eval_decode_mse | 0.1122 | 0.0215 |
| probe_r2 | 0.6180 | 0.0347 |
| rep_loss_tail | 0.0211 | 0.0013 |
| rep_loss_head | 0.3347 | 0.0261 |

### 边界

- In-distribution control: shift == source_var, so target dynamics are drawn like a source environment. The target environment is still a new environment; TTT adapts to it. Interpret the observation-space comparison with this control in mind.

### 解读

- P10 predicts in a learned latent space from noisy observations; its predictions are decoded back to observation space with a source-only ridge decoder for comparison with the direct observation MLP.
- The primary arm adapts only the predictor readout on the target stream; the secondary arm adapts the whole predictor; the encoder and target encoder stay frozen from source training.
- The direct observation MLP predicts next observations directly and adapts all its weights prequentially; it is the fair observation-space baseline.
- The primary comparison is rep_readout_ttt minus direct_obs_ttt on post-warmup observation MSE; a negative paired CI supports the representation approach in this toy.
- If the rep-minus-direct difference is positive with CI above zero, the representation bottleneck/readout-only TTT does not beat the direct observation MLP in this toy; report that negative result rather than hiding it.
- The shift == source_var control does not guarantee TTT improvement: single-row online updates on noisy observations can drift or hurt; the control is reported as-is.
- All numbers are synthetic toy results; no statement about real Agent environments or real JEPA models.
