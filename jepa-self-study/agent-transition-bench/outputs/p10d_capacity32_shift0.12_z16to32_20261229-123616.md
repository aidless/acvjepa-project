【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p10d_capacity32
- Config tag: shift0.12_z16to32
- Timestamp: 20261229-123616
- Seed: 42
- JSON artifact: `p10d_capacity32_shift0.12_z16to32_20261229-123616.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、随机观测投影、NumPy 手写小 encoder/predictor 与 Ridge 解码器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、对照设计与统计口径。

## P10d 最后容量点：z_dim 16 → 32（合成）

- seeds=5  seed_base=42  shift=0.12  z_dim: 16 → 32  o_dim=32  obs_noise=0.1
- 其他超参不变：rep_hidden=32 steps=400 batch=64 lr=0.005 ema_tau=0.99; decoder linear alpha=0.01, MLP hidden=32 steps=400
- P10c 连续性检查：z=16 小臂 vs P10c 大臂最大绝对差 0.00e+00 （容差 1e-09）

### 两臂指标（tail MSE，5 种子均值 ± 标准差）

| 指标 | z_dim small | z_dim large | large−small | large 更低的种子 |
|---|---:|---:|---:|---:|
| floor_linear_source_eval | 0.0465 ± 0.0102 | 0.0080 ± 0.0017 | -0.0385 | 5/5 |
| floor_linear_target_true | 0.0414 ± 0.0100 | 0.0062 ± 0.0017 | -0.0352 | 5/5 |
| floor_mlp_source_eval | 0.0456 ± 0.0089 | 0.0104 ± 0.0022 | -0.0351 | 5/5 |
| floor_mlp_target_true | 0.0417 ± 0.0070 | 0.0084 ± 0.0018 | -0.0333 | 5/5 |
| obs_frozen_linear | 0.0591 ± 0.0063 | 0.0436 ± 0.0022 | -0.0155 | 5/5 |
| obs_readout_linear | 0.0575 ± 0.0101 | 0.0356 ± 0.0026 | -0.0220 | 5/5 |
| obs_predictor_linear | 0.0673 ± 0.0120 | 0.0551 ± 0.0079 | -0.0122 | 5/5 |
| obs_frozen_mlp_decoder | 0.0592 ± 0.0068 | 0.0440 ± 0.0010 | -0.0152 | 5/5 |
| obs_readout_mlp_decoder | 0.0571 ± 0.0074 | 0.0353 ± 0.0024 | -0.0218 | 5/5 |
| latent_frozen | 0.0253 ± 0.0024 | 0.0253 ± 0.0025 | -0.0000 | 2/5 |
| latent_readout | 0.0236 ± 0.0016 | 0.0240 ± 0.0011 | 0.0004 | 1/5 |
| latent_predictor | 0.0252 ± 0.0017 | 0.0296 ± 0.0019 | 0.0045 | 0/5 |
| direct_obs_frozen | 0.0282 ± 0.0027 | 0.0282 ± 0.0027 | 0.0000 | 0/5 |
| direct_obs_ttt | 0.0357 ± 0.0029 | 0.0357 ± 0.0029 | 0.0000 | 0/5 |

### readout TTT − direct obs TTT（同臂配对 bootstrap）

| arm | diff mean | diff std | CI95 upper<0 seeds |
|---|---:|---:|---:|
| cap_small (z_dim=16) | 0.0218 | 0.0084 | 0/5 |
| cap_large (z_dim=32) | -0.0002 | 0.0031 | 2/5 |

### 解读与边界

- Floors are MSE of decoding the true target embedding E_t(o_{t+1}) to o_{t+1}; a lower floor means the representation retains more observation information.
- Only z_dim changes; z=16 is the P10c large arm, so the small arm must reproduce it numerically (continuity check).
- If the z=32 floor stops improving or the readout observation MSE still exceeds the direct observation MLP-TTT, the P10 line closes as a resolution limit plus negative result under this synthetic observation setup.
- Result is synthetic toy only; no real JEPA encoder and no real Agent data.
