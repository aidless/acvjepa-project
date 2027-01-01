【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p10g_encoder_ttt
- Config tag: shift0.12_enc_ttt
- Timestamp: 20261229-132547
- Seed: 42
- JSON artifact: `p10g_encoder_ttt_shift0.12_enc_ttt_20261229-132547.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、随机观测投影、NumPy 手写小 encoder/predictor 与 Ridge 解码器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、对照设计与统计口径。

## P10g 在线 encoder 适应诊断（P10 predictor-TTT 上只加 online E 更新，合成）

- seeds=5  seed_base=42  shift=0.12  z_dim=8  o_dim=32  obs_noise=0.1
- 不变：rep_hidden=32 steps=400 batch=64 lr=0.005 ema_tau=0.99 rep_ttt_lr=0.01; decoder linear alpha=0.01; direct hidden=32 steps=400 ttt_lr=0.01
- 唯一变化：相对 P10 predictor-TTT（只更新 P），encoder+predictor 臂把 online encoder E 也按预序做 latent-MSE 更新；target encoder 仍冻结。

### 观测 tail MSE（5 种子均值 ± 标准差）

| 臂 | obs mse_tail |
|---|---:|
| rep_frozen | 0.0938 ± 0.0181 |
| rep_readout_ttt | 0.0965 ± 0.0207 |
| rep_predictor_ttt（P10 基线） | 0.0984 ± 0.0215 |
| **rep_encoder_ttt（P10g）** | 0.1114 ± 0.0253 |
| direct_obs_ttt | 0.0357 ± 0.0029 |

### 配对比较（tail MSE；enc−X<0 表示 enc 更低）

| 比较 | diff mean | diff std | enc 更低的种子 / CI<0（direct 行） |
|---|---:|---:|---:|
| enc_minus_direct | 0.0756 | 0.0234 | CI95 upper<0: 0/5 |
| enc_minus_predictor | 0.0129 | 0.0055 | CI95 upper<0: 0/5 |
| enc_minus_readout | 0.0149 | 0.0063 | seed-level lower: 0/5 |
| enc_minus_frozen | 0.0176 | 0.0089 | seed-level lower: 0/5 |

### 解读与边界

- enc_obs_mse_tail is the primary metric; lower is better.
- enc_minus_direct and enc_minus_predictor use per-seed trajectory-group bootstrap CI; the readout/frozen rows report seed-level mean/std and lower-seed counts only.
- If enc is lower than direct on all seeds (CI<0), adapting the online encoder closes the observed gap.
- If enc improves over predictor-TTT but still loses to direct, encoder adaptation helps but is insufficient; if not, this online encoder adaptation is not the answer in this toy.
- Synthetic toy only: 600 source rows, small NumPy encoder; no real JEPA/data, no closed loop.
