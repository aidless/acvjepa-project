【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p10e_readout_loss
- Config tag: shift0.12_latentvsobs
- Timestamp: 20261229-125738
- Seed: 42
- JSON artifact: `p10e_readout_loss_shift0.12_latentvsobs_20261229-125738.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、随机观测投影、NumPy 手写小 encoder/predictor 与 Ridge 解码器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、对照设计与统计口径。

## P10e Readout-TTT 损失空间诊断（仅改 readout 的梯度损失，合成）

- seeds=5  seed_base=42  shift=0.12  z_dim=8  o_dim=32  obs_noise=0.1
- 不变：rep_hidden=32 steps=400 batch=64 lr=0.005 ema_tau=0.99 rep_ttt_lr=0.01; direct hidden=32 steps=400 lr=0.02; decoder linear alpha=0.01
- latent arm：readout 用对 `E_t(o_{t+1})` 的 latent MSE 更新；obs arm：readout 用经 source-fit ridge 解码器 D 的观测 MSE 更新。D 仅源训练、更新只用当前观测。

### 两臂指标（tail MSE，5 种子均值 ± 标准差）

| 指标 | latent arm | obs arm | obs−latent | obs 更低的种子 |
|---|---:|---:|---:|---:|
| obs_readout_mse_tail | 0.0965 ± 0.0207 | 0.0735 ± 0.0180 | -0.0230 | 5/5 |
| latent_readout_mse_tail | 0.0247 ± 0.0017 | 0.0329 ± 0.0069 | 0.0082 | 0/5 |
| obs_predictor_mse_tail | 0.0984 ± 0.0215 | 0.0984 ± 0.0215 | 0.0000 | 0/5 |
| obs_frozen_mse_tail | 0.0938 ± 0.0181 | 0.0938 ± 0.0181 | 0.0000 | 0/5 |
| direct_obs_ttt_mse_tail | 0.0357 ± 0.0029 | 0.0357 ± 0.0029 | 0.0000 | 0/5 |
| readout_minus_direct_diff | 0.0608 ± 0.0190 | 0.0377 ± 0.0155 | -0.0230 | 5/5 |

### readout TTT − direct obs TTT（同臂配对 bootstrap）

| arm | diff mean | diff std | CI95 upper<0 seeds |
|---|---:|---:|---:|
| latent | 0.0608 | 0.0190 | 0/5 |
| obs | 0.0377 | 0.0155 | 0/5 |

### 解读与边界

- obs_readout_mse_tail is the primary metric; lower is better.
- latent_readout_mse_tail is not comparable across loss arms in isolation; it is shown to see how observation-aligned updates trade latent error for observation error.
- If the obs arm reduces obs_readout_mse_tail (paired obs-low on all seeds) and its readout-minus-direct CI closes, readout loss-space mismatch was the limiting factor.
- If the obs arm still loses to direct observation MLP-TTT (0/5 CI<0 or gap still positive), loss-space mismatch is not the main residual gap in this toy.
- Synthetic toy only: no real JEPA encoder, no real Agent stream, no closed loop.
