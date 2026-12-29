【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p10d_capacity32
- Config tag: shift0.6_z16to32
- Timestamp: 20261229-123610
- Seed: 42
- JSON artifact: `p10d_capacity32_shift0.6_z16to32_20261229-123610.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、随机观测投影、NumPy 手写小 encoder/predictor 与 Ridge 解码器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、对照设计与统计口径。

## P10d 最后容量点：z_dim 16 → 32（合成）

- seeds=5  seed_base=42  shift=0.6  z_dim: 16 → 32  o_dim=32  obs_noise=0.1
- 其他超参不变：rep_hidden=32 steps=400 batch=64 lr=0.005 ema_tau=0.99; decoder linear alpha=0.01, MLP hidden=32 steps=400
- P10c 连续性检查：z=16 小臂 vs P10c 大臂最大绝对差 0.00e+00 （容差 1e-09）

### 两臂指标（tail MSE，5 种子均值 ± 标准差）

| 指标 | z_dim small | z_dim large | large−small | large 更低的种子 |
|---|---:|---:|---:|---:|
| floor_linear_source_eval | 0.0465 ± 0.0102 | 0.0080 ± 0.0017 | -0.0385 | 5/5 |
| floor_linear_target_true | 0.0561 ± 0.0118 | 0.0095 ± 0.0034 | -0.0467 | 5/5 |
| floor_mlp_source_eval | 0.0456 ± 0.0089 | 0.0104 ± 0.0022 | -0.0351 | 5/5 |
| floor_mlp_target_true | 0.0580 ± 0.0143 | 0.0117 ± 0.0038 | -0.0463 | 5/5 |
| obs_frozen_linear | 0.2125 ± 0.0114 | 0.2068 ± 0.0156 | -0.0057 | 3/5 |
| obs_readout_linear | 0.0955 ± 0.0143 | 0.0717 ± 0.0090 | -0.0238 | 4/5 |
| obs_predictor_linear | 0.0901 ± 0.0126 | 0.0720 ± 0.0093 | -0.0180 | 5/5 |
| obs_frozen_mlp_decoder | 0.2176 ± 0.0164 | 0.2075 ± 0.0162 | -0.0102 | 4/5 |
| obs_readout_mlp_decoder | 0.0966 ± 0.0140 | 0.0693 ± 0.0090 | -0.0273 | 4/5 |
| latent_frozen | 0.1063 ± 0.0323 | 0.0961 ± 0.0218 | -0.0103 | 4/5 |
| latent_readout | 0.0362 ± 0.0052 | 0.0372 ± 0.0051 | 0.0011 | 2/5 |
| latent_predictor | 0.0272 ± 0.0017 | 0.0344 ± 0.0021 | 0.0071 | 0/5 |
| direct_obs_frozen | 0.1910 ± 0.0189 | 0.1910 ± 0.0189 | 0.0000 | 0/5 |
| direct_obs_ttt | 0.0449 ± 0.0037 | 0.0449 ± 0.0037 | 0.0000 | 0/5 |

### readout TTT − direct obs TTT（同臂配对 bootstrap）

| arm | diff mean | diff std | CI95 upper<0 seeds |
|---|---:|---:|---:|
| cap_small (z_dim=16) | 0.0506 | 0.0128 | 0/5 |
| cap_large (z_dim=32) | 0.0268 | 0.0078 | 0/5 |

### 解读与边界

- Floors are MSE of decoding the true target embedding E_t(o_{t+1}) to o_{t+1}; a lower floor means the representation retains more observation information.
- Only z_dim changes; z=16 is the P10c large arm, so the small arm must reproduce it numerically (continuity check).
- If the z=32 floor stops improving or the readout observation MSE still exceeds the direct observation MLP-TTT, the P10 line closes as a resolution limit plus negative result under this synthetic observation setup.
- Result is synthetic toy only; no real JEPA encoder and no real Agent data.
