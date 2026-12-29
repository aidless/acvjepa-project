【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p10c_capacity
- Config tag: shift0.6_z8to16
- Timestamp: 20261229-122944
- Seed: 42
- JSON artifact: `p10c_capacity_shift0.6_z8to16_20261229-122944.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、随机观测投影、NumPy 手写小 encoder/predictor 与 Ridge 解码器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、对照设计与统计口径。

## P10c 表征容量诊断：仅改变 z_dim（合成）

- seeds=5  seed_base=42  shift=0.6  z_dim: 8 → 16  o_dim=32  obs_noise=0.1
- 其他超参不变：rep_hidden=32 steps=400 batch=64 lr=0.005 ema_tau=0.99; decoder linear alpha=0.01, MLP hidden=32 steps=400

### 两臂指标（tail MSE，5 种子均值 ± 标准差）

| 指标 | z_dim small | z_dim large | large−small | large 更低的种子 |
|---|---:|---:|---:|---:|
| floor_linear_source_eval | 0.1122 ± 0.0215 | 0.0465 ± 0.0102 | -0.0657 | 5/5 |
| floor_linear_target_true | 0.1366 ± 0.0257 | 0.0561 ± 0.0118 | -0.0804 | 5/5 |
| floor_mlp_source_eval | 0.1134 ± 0.0197 | 0.0456 ± 0.0089 | -0.0678 | 5/5 |
| floor_mlp_target_true | 0.1370 ± 0.0244 | 0.0580 ± 0.0143 | -0.0791 | 5/5 |
| obs_frozen_linear | 0.2332 ± 0.0145 | 0.2125 ± 0.0114 | -0.0206 | 4/5 |
| obs_readout_linear | 0.1527 ± 0.0246 | 0.0955 ± 0.0143 | -0.0572 | 5/5 |
| obs_predictor_linear | 0.1475 ± 0.0253 | 0.0901 ± 0.0126 | -0.0574 | 5/5 |
| obs_frozen_mlp_decoder | 0.2356 ± 0.0159 | 0.2176 ± 0.0164 | -0.0180 | 4/5 |
| obs_readout_mlp_decoder | 0.1539 ± 0.0220 | 0.0966 ± 0.0140 | -0.0573 | 5/5 |
| latent_frozen | 0.0791 ± 0.0166 | 0.1063 ± 0.0323 | 0.0273 | 1/5 |
| latent_readout | 0.0292 ± 0.0019 | 0.0362 ± 0.0052 | 0.0070 | 0/5 |
| latent_predictor | 0.0255 ± 0.0018 | 0.0272 ± 0.0017 | 0.0017 | 2/5 |
| direct_obs_frozen | 0.1910 ± 0.0189 | 0.1910 ± 0.0189 | 0.0000 | 0/5 |
| direct_obs_ttt | 0.0449 ± 0.0037 | 0.0449 ± 0.0037 | 0.0000 | 0/5 |

### readout TTT − direct obs TTT（同臂配对 bootstrap）

| arm | diff mean | diff std | CI95 upper<0 seeds |
|---|---:|---:|---:|
| cap_small (z_dim=8) | 0.1078 | 0.0236 | 0/5 |
| cap_large (z_dim=16) | 0.0506 | 0.0128 | 0/5 |

### 解读与边界

- Floors are MSE of decoding the true target embedding E_t(o_{t+1}) to o_{t+1}; a lower floor means the representation retains more observation information.
- Only z_dim changes; stream, seed set, decoders and evaluation rows are identical across arms.
- If the larger-z floor drops but the P10 readout observation MSE remains above the direct observation MLP-TTT, capacity helps the bottleneck but does not close the gap in this toy.
- Result is synthetic toy only; no real JEPA encoder and no real Agent data.
