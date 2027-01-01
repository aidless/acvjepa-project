【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p10f_combined
- Config tag: shift0.6_z32_interaction
- Timestamp: 20261229-130740
- Seed: 42
- JSON artifact: `p10f_combined_shift0.6_z32_interaction_20261229-130740.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、随机观测投影、NumPy 手写小 encoder/predictor 与 Ridge 解码器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、对照设计与统计口径。

## P10f z=32 下的 readout 损失空间检验（交互诊断，合成）

- seeds=5  seed_base=42  shift=0.6  z_dim=32  o_dim=32  obs_noise=0.1
- 不变：rep_hidden=32 steps=400 batch=64 lr=0.005 ema_tau=0.99 rep_ttt_lr=0.01; direct hidden=32 steps=400 lr=0.02; decoder linear alpha=0.01
- latent arm：readout 用对 `E_t(o_{t+1})` 的 latent MSE 更新；obs arm：readout 用经 source-fit ridge 解码器 D 的观测 MSE 更新。D 仅源训练、更新只用当前观测。
- P10d 连续性检查：latent 臂 vs P10d z=32 大臂最大绝对差 0.00e+00（容差 1e-09）

### 两臂指标（tail MSE，5 种子均值 ± 标准差）

| 指标 | latent arm | obs arm | obs−latent | obs 更低的种子 |
|---|---:|---:|---:|---:|
| obs_readout_mse_tail | 0.0717 ± 0.0090 | 0.1068 ± 0.0260 | 0.0351 | 0/5 |
| latent_readout_mse_tail | 0.0372 ± 0.0051 | 0.0549 ± 0.0121 | 0.0177 | 0/5 |
| obs_predictor_mse_tail | 0.0720 ± 0.0093 | 0.0720 ± 0.0093 | 0.0000 | 0/5 |
| obs_frozen_mse_tail | 0.2068 ± 0.0156 | 0.2068 ± 0.0156 | 0.0000 | 0/5 |
| direct_obs_ttt_mse_tail | 0.0449 ± 0.0037 | 0.0449 ± 0.0037 | 0.0000 | 0/5 |
| readout_minus_direct_diff | 0.0268 ± 0.0078 | 0.0619 ± 0.0243 | 0.0351 | 0/5 |

### readout TTT − direct obs TTT（同臂配对 bootstrap）

| arm | diff mean | diff std | CI95 upper<0 seeds |
|---|---:|---:|---:|
| latent | 0.0268 | 0.0078 | 0/5 |
| obs | 0.0619 | 0.0243 | 0/5 |

### 解读与边界

- The latent arm at z=32 must reproduce P10d's large arm (readout, direct, gap mean/std); verified by the --p10d-json gate or omitted when not supplied.
- P10e at z=8 found the observation-aligned readout halved the gap; P10f tests whether that fix transfers to z=32.
- If obs_readout_mse_tail is lower than the latent arm on all seeds at z=32, the two fixes combine; if it is higher, loss space and capacity interact.
- Best-known-configuration check only; still synthetic toy, no real JEPA encoder, no real Agent data, no closed loop.
