【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p10c_capacity
- Config tag: shift0.12_z8to16
- Timestamp: 20261229-122949
- Seed: 42
- JSON artifact: `p10c_capacity_shift0.12_z8to16_20261229-122949.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、随机观测投影、NumPy 手写小 encoder/predictor 与 Ridge 解码器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、对照设计与统计口径。

## P10c 表征容量诊断：仅改变 z_dim（合成）

- seeds=5  seed_base=42  shift=0.12  z_dim: 8 → 16  o_dim=32  obs_noise=0.1
- 其他超参不变：rep_hidden=32 steps=400 batch=64 lr=0.005 ema_tau=0.99; decoder linear alpha=0.01, MLP hidden=32 steps=400

### 两臂指标（tail MSE，5 种子均值 ± 标准差）

| 指标 | z_dim small | z_dim large | large−small | large 更低的种子 |
|---|---:|---:|---:|---:|
| floor_linear_source_eval | 0.1122 ± 0.0215 | 0.0465 ± 0.0102 | -0.0657 | 5/5 |
| floor_linear_target_true | 0.0915 ± 0.0183 | 0.0414 ± 0.0100 | -0.0501 | 5/5 |
| floor_mlp_source_eval | 0.1134 ± 0.0197 | 0.0456 ± 0.0089 | -0.0678 | 5/5 |
| floor_mlp_target_true | 0.0906 ± 0.0153 | 0.0417 ± 0.0070 | -0.0489 | 5/5 |
| obs_frozen_linear | 0.0938 ± 0.0181 | 0.0591 ± 0.0063 | -0.0347 | 5/5 |
| obs_readout_linear | 0.0965 ± 0.0207 | 0.0575 ± 0.0101 | -0.0390 | 5/5 |
| obs_predictor_linear | 0.0984 ± 0.0215 | 0.0673 ± 0.0120 | -0.0311 | 5/5 |
| obs_frozen_mlp_decoder | 0.0921 ± 0.0153 | 0.0592 ± 0.0068 | -0.0330 | 5/5 |
| obs_readout_mlp_decoder | 0.0954 ± 0.0184 | 0.0571 ± 0.0074 | -0.0383 | 5/5 |
| latent_frozen | 0.0247 ± 0.0016 | 0.0253 ± 0.0024 | 0.0006 | 1/5 |
| latent_readout | 0.0247 ± 0.0017 | 0.0236 ± 0.0016 | -0.0011 | 3/5 |
| latent_predictor | 0.0246 ± 0.0018 | 0.0252 ± 0.0017 | 0.0006 | 1/5 |
| direct_obs_frozen | 0.0282 ± 0.0027 | 0.0282 ± 0.0027 | 0.0000 | 0/5 |
| direct_obs_ttt | 0.0357 ± 0.0029 | 0.0357 ± 0.0029 | 0.0000 | 0/5 |

### readout TTT − direct obs TTT（同臂配对 bootstrap）

| arm | diff mean | diff std | CI95 upper<0 seeds |
|---|---:|---:|---:|
| cap_small (z_dim=8) | 0.0608 | 0.0190 | 0/5 |
| cap_large (z_dim=16) | 0.0218 | 0.0084 | 0/5 |

### 解读与边界

- Floors are MSE of decoding the true target embedding E_t(o_{t+1}) to o_{t+1}; a lower floor means the representation retains more observation information.
- Only z_dim changes; stream, seed set, decoders and evaluation rows are identical across arms.
- If the larger-z floor drops but the P10 readout observation MSE remains above the direct observation MLP-TTT, capacity helps the bottleneck but does not close the gap in this toy.
- Result is synthetic toy only; no real JEPA encoder and no real Agent data.
