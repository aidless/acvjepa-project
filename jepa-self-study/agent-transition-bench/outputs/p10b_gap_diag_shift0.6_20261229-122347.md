【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p10b_gap_diag
- Config tag: shift0.6
- Timestamp: 20261229-122347
- Seed: 42
- JSON artifact: `p10b_gap_diag_shift0.6_20261229-122347.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、随机观测投影、NumPy 手写小 encoder/predictor 与 Ridge 解码器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、对照设计与统计口径。

## P10b 差距诊断：解码器地板与 P10 各臂（合成）

- seeds=5  seed_base=42  shift=0.6  o_dim=32  obs_noise=0.1  z_dim=8
- decoder: linear ridge alpha=0.01; MLP hidden=32 steps=400 batch=64 lr=0.02

### 解码器地板（MSE，越低越好；真实 target embedding 解码到观测）

| decoder | source_eval floor | target_true floor |
|---|---:|---:|
| linear | 0.1122 ± 0.0215 | 0.1366 ± 0.0257 |
| mlp | 0.1134 ± 0.0197 | 0.1370 ± 0.0244 |

### P10 观测空间 tail MSE（同解码器下）

| arm | linear decoder | MLP decoder | latent tail MSE |
|---|---:|---:|---:|
| frozen | 0.2332 ± 0.0145 | 0.2356 ± 0.0159 | 0.0791 |
| readout_ttt | 0.1527 ± 0.0246 | 0.1539 ± 0.0220 | 0.0292 |
| predictor_ttt | 0.1475 ± 0.0253 | 0.1487 ± 0.0232 | 0.0255 |

### 直接观测 MLP 基线（tail MSE）

- frozen: 0.1910 ± 0.0189
- TTT: 0.0449 ± 0.0037

### 配对 bootstrap（tail 平方误差差，按轨迹组）

| comparison | diff mean | diff std | seeds CI95 upper<0 |
|---|---:|---:|---:|
| readout_ttt__linear_minus_direct_obs_ttt | 0.1078 | 0.0236 | 0/5 |
| readout_ttt__mlp_minus_direct_obs_ttt | 0.1090 | 0.0205 | 0/5 |
| predictor_ttt__mlp_minus_direct_obs_ttt | 0.1038 | 0.0222 | 0/5 |
| readout_ttt__mlp_minus_linear | 0.0012 | 0.0064 | 1/5 |
| frozen__mlp_minus_linear | 0.0025 | 0.0096 | 1/5 |

### 解读

- Decoder floor = MSE of decoding the true target embedding E_t(o_{t+1}) to the observed o_{t+1}; no latent predictor can do better than that floor with the same decoder on those rows.
- If the linear-decoder floor exceeds the direct observation MLP-TTT error, the linear decoder alone makes the P10 observation-space comparison hard; a nonlinear decoder is tested as the other arm.
- If the nonlinear-decoder floor falls below the direct baseline but P10 decoded predictions still exceed it, the remaining gap is latent prediction/readout capacity, not the decoder.
- All numbers are synthetic toy results; no statement about real JEPA encoders or real environments.
