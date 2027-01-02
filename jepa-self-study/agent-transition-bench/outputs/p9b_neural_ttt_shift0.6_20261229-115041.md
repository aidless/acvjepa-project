【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p9b_neural_ttt
- Config tag: shift0.6
- Timestamp: 20261229-115041
- Seed: 42
- JSON artifact: `p9b_neural_ttt_shift0.6_20261229-115041.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、NumPy 线性 Ridge 与手写小 MLP 生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、有监督/在线适应对照与统计口径。

## P9b 神经预测器（NumPy MLP）的测试时适应与 Ridge-TTT 对照（合成）

- seeds=5  seed_base=42  dim=8  n_actions=5
- source: 4 envs × 150 transitions (source_var=0.12)
- target: shift=0.6  stream 40×20  warmup=20
- ridge_alpha=1.0  noise=0.05  bootstrap=500
- mlp: hidden=32  source_steps=400  batch=64  lr=0.02  ttt_lr=0.01  clip=5.0

### 一步预测（MSE / cosine，full 与 post-warmup tail）

| Method | MSE full | MSE tail | cosine full | cosine tail |
|---|---:|---:|---:|---:|
| ridge_frozen | 0.1711 ± 0.0270 | 0.1712 ± 0.0272 | 0.6852 ± 0.0948 | 0.6850 ± 0.0954 |
| ridge_ttt | 0.0802 ± 0.0102 | 0.0781 ± 0.0099 | 0.8768 ± 0.0308 | 0.8812 ± 0.0298 |
| ridge_oracle | 0.0119 ± 0.0032 | 0.0119 ± 0.0032 | 0.9872 ± 0.0021 | 0.9871 ± 0.0021 |
| mlp_frozen | 0.1778 ± 0.0319 | 0.1779 ± 0.0321 | 0.6869 ± 0.0926 | 0.6867 ± 0.0931 |
| mlp_ttt | 0.0182 ± 0.0015 | 0.0156 ± 0.0017 | 0.9740 ± 0.0032 | 0.9784 ± 0.0032 |
| mlp_oracle | 0.0030 ± 0.0001 | 0.0030 ± 0.0001 | 0.9958 ± 0.0006 | 0.9958 ± 0.0006 |

说明：表内均为 5 种子均值 ± 标准差；配对比较见下。

### 配对 bootstrap（tail 平方误差差，按轨迹组重采样）

| comparison | diff mean | diff std | seeds with CI95 upper < 0 |
|---|---:|---:|---:|
| mlp_ttt_minus_ridge_ttt | -0.0626 | 0.0098 | 5/5 |
| mlp_ttt_minus_mlp_frozen | -0.1624 | 0.0322 | 5/5 |
| ridge_ttt_minus_ridge_frozen | -0.0931 | 0.0175 | 5/5 |

### 适应曲线（预序列 MSE，按 block 均值）

| block | MLP mean | MLP std | Ridge mean | Ridge std |
|---:|---:|---:|---:|---:|
| 0 | 0.1105 | 0.0151 | 0.1607 | 0.0266 |
| 1 | 0.0550 | 0.0213 | 0.1587 | 0.0142 |
| 2 | 0.0284 | 0.0096 | 0.1464 | 0.0261 |
| 3 | 0.0200 | 0.0061 | 0.1281 | 0.0189 |
| 4 | 0.0193 | 0.0050 | 0.1273 | 0.0168 |
| 5 | 0.0196 | 0.0064 | 0.1162 | 0.0224 |
| 6 | 0.0164 | 0.0036 | 0.1144 | 0.0198 |
| 7 | 0.0163 | 0.0037 | 0.1067 | 0.0261 |
| 8 | 0.0157 | 0.0040 | 0.0973 | 0.0060 |
| 9 | 0.0146 | 0.0027 | 0.0956 | 0.0131 |
| 10 | 0.0120 | 0.0036 | 0.0920 | 0.0190 |
| 11 | 0.0124 | 0.0019 | 0.0819 | 0.0145 |
| 12 | 0.0139 | 0.0023 | 0.0841 | 0.0137 |
| 13 | 0.0158 | 0.0034 | 0.0803 | 0.0189 |
| 14 | 0.0129 | 0.0013 | 0.0714 | 0.0069 |
| 15 | 0.0153 | 0.0031 | 0.0717 | 0.0074 |
| 16 | 0.0152 | 0.0014 | 0.0684 | 0.0097 |
| 17 | 0.0131 | 0.0011 | 0.0655 | 0.0076 |
| 18 | 0.0113 | 0.0010 | 0.0668 | 0.0100 |
| 19 | 0.0121 | 0.0010 | 0.0574 | 0.0085 |
| 20 | 0.0127 | 0.0012 | 0.0567 | 0.0065 |
| 21 | 0.0114 | 0.0031 | 0.0561 | 0.0085 |
| 22 | 0.0109 | 0.0023 | 0.0488 | 0.0050 |
| 23 | 0.0114 | 0.0019 | 0.0527 | 0.0045 |
| 24 | 0.0107 | 0.0024 | 0.0462 | 0.0077 |
| 25 | 0.0108 | 0.0026 | 0.0495 | 0.0060 |
| 26 | 0.0101 | 0.0027 | 0.0512 | 0.0052 |
| 27 | 0.0119 | 0.0025 | 0.0466 | 0.0035 |
| 28 | 0.0123 | 0.0039 | 0.0457 | 0.0041 |
| 29 | 0.0099 | 0.0020 | 0.0433 | 0.0054 |
| 30 | 0.0111 | 0.0027 | 0.0394 | 0.0034 |
| 31 | 0.0106 | 0.0037 | 0.0401 | 0.0049 |

### OOD 检测（frozen 残差，p95 source 阈值）

| family | AUROC mean | AUROC std | threshold | source flag | target flag |
|---|---:|---:|---:|---:|---:|
| ridge | 0.9893 | 0.0087 | 0.0587 | 0.0500 | 0.9793 |
| mlp | 0.9997 | 0.0005 | 0.0183 | 0.0500 | 0.9988 |

### 边界

- Dynamics shift: target action effects are drawn with scale `shift` around the same base effect table. Both Ridge-TTT and MLP-TTT update prequentially on the target stream (predict, observe, update). The offline target oracles are in-sample upper bounds, not deployable.

### 解读

- P9b reuses P9's generator with the same seed and call order, so the target stream and trajectory groups are identical to P9's; Ridge-TTT numbers should match P9 for the same config.
- The paired bootstrap tests MLP-TTT minus Ridge-TTT squared-error difference over the post-warmup tail, resampling trajectory groups.
- The offline oracle (Ridge or MLP fitted on all target rows) is an in-sample upper bound and not deployable.
- The OOD gate compares source-eval residuals to target-stream residuals of each frozen predictor at its p95 source threshold.
- All numbers are synthetic toy results; no statement about real Agent environments or real JEPA models.
