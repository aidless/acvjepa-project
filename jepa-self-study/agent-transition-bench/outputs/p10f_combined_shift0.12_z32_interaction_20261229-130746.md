【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p10f_combined
- Config tag: shift0.12_z32_interaction
- Timestamp: 20261229-130746
- Seed: 42
- JSON artifact: `p10f_combined_shift0.12_z32_interaction_20261229-130746.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、随机观测投影、NumPy 手写小 encoder/predictor 与 Ridge 解码器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、对照设计与统计口径。

## P10f z=32 下的 readout 损失空间检验（交互诊断，合成）

- seeds=5  seed_base=42  shift=0.12  z_dim=32  o_dim=32  obs_noise=0.1
- 不变：rep_hidden=32 steps=400 batch=64 lr=0.005 ema_tau=0.99 rep_ttt_lr=0.01; direct hidden=32 steps=400 lr=0.02; decoder linear alpha=0.01
- latent arm：readout 用对 `E_t(o_{t+1})` 的 latent MSE 更新；obs arm：readout 用经 source-fit ridge 解码器 D 的观测 MSE 更新。D 仅源训练、更新只用当前观测。
- P10d 连续性检查：latent 臂 vs P10d z=32 大臂最大绝对差 0.00e+00（容差 1e-09）

### 两臂指标（tail MSE，5 种子均值 ± 标准差）

| 指标 | latent arm | obs arm | obs−latent | obs 更低的种子 |
|---|---:|---:|---:|---:|
| obs_readout_mse_tail | 0.0356 ± 0.0026 | 0.0628 ± 0.0127 | 0.0272 | 0/5 |
| latent_readout_mse_tail | 0.0240 ± 0.0011 | 0.0230 ± 0.0019 | -0.0010 | 4/5 |
| obs_predictor_mse_tail | 0.0551 ± 0.0079 | 0.0551 ± 0.0079 | 0.0000 | 0/5 |
| obs_frozen_mse_tail | 0.0436 ± 0.0022 | 0.0436 ± 0.0022 | 0.0000 | 0/5 |
| direct_obs_ttt_mse_tail | 0.0357 ± 0.0029 | 0.0357 ± 0.0029 | 0.0000 | 0/5 |
| readout_minus_direct_diff | -0.0002 ± 0.0031 | 0.0271 ± 0.0123 | 0.0272 | 0/5 |

### readout TTT − direct obs TTT（同臂配对 bootstrap）

| arm | diff mean | diff std | CI95 upper<0 seeds |
|---|---:|---:|---:|
| latent | -0.0002 | 0.0031 | 2/5 |
| obs | 0.0271 | 0.0123 | 0/5 |

### 解读与边界

- The latent arm at z=32 must reproduce P10d's large arm (readout, direct, gap mean/std); verified by the --p10d-json gate or omitted when not supplied.
- P10e at z=8 found the observation-aligned readout halved the gap; P10f tests whether that fix transfers to z=32.
- If obs_readout_mse_tail is lower than the latent arm on all seeds at z=32, the two fixes combine; if it is higher, loss space and capacity interact.
- Best-known-configuration check only; still synthetic toy, no real JEPA encoder, no real Agent data, no closed loop.
