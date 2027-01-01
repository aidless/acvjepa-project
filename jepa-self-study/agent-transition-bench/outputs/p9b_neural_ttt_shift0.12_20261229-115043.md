【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p9b_neural_ttt
- Config tag: shift0.12
- Timestamp: 20261229-115043
- Seed: 42
- JSON artifact: `p9b_neural_ttt_shift0.12_20261229-115043.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、NumPy 线性 Ridge 与手写小 MLP 生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、有监督/在线适应对照与统计口径。

## P9b 神经预测器（NumPy MLP）的测试时适应与 Ridge-TTT 对照（合成）

- seeds=5  seed_base=42  dim=8  n_actions=5
- source: 4 envs × 150 transitions (source_var=0.12)
- target: shift=0.12  stream 40×20  warmup=20
- ridge_alpha=1.0  noise=0.05  bootstrap=500
- mlp: hidden=32  source_steps=400  batch=64  lr=0.02  ttt_lr=0.01  clip=5.0

### 一步预测（MSE / cosine，full 与 post-warmup tail）

| Method | MSE full | MSE tail | cosine full | cosine tail |
|---|---:|---:|---:|---:|
| ridge_frozen | 0.0236 ± 0.0030 | 0.0236 ± 0.0031 | 0.9575 ± 0.0180 | 0.9573 ± 0.0183 |
| ridge_ttt | 0.0142 ± 0.0017 | 0.0140 ± 0.0017 | 0.9764 ± 0.0081 | 0.9767 ± 0.0081 |
| ridge_oracle | 0.0066 ± 0.0014 | 0.0066 ± 0.0014 | 0.9896 ± 0.0007 | 0.9896 ± 0.0007 |
| mlp_frozen | 0.0137 ± 0.0028 | 0.0138 ± 0.0029 | 0.9643 ± 0.0203 | 0.9642 ± 0.0206 |
| mlp_ttt | 0.0095 ± 0.0010 | 0.0092 ± 0.0010 | 0.9793 ± 0.0053 | 0.9798 ± 0.0053 |
| mlp_oracle | 0.0030 ± 0.0002 | 0.0030 ± 0.0002 | 0.9931 ± 0.0020 | 0.9931 ± 0.0021 |

说明：表内均为 5 种子均值 ± 标准差；配对比较见下。

### 配对 bootstrap（tail 平方误差差，按轨迹组重采样）

| comparison | diff mean | diff std | seeds with CI95 upper < 0 |
|---|---:|---:|---:|
| mlp_ttt_minus_ridge_ttt | -0.0048 | 0.0012 | 5/5 |
| mlp_ttt_minus_mlp_frozen | -0.0046 | 0.0034 | 5/5 |
| ridge_ttt_minus_ridge_frozen | -0.0096 | 0.0017 | 5/5 |

### 适应曲线（预序列 MSE，按 block 均值）

| block | MLP mean | MLP std | Ridge mean | Ridge std |
|---:|---:|---:|---:|---:|
| 0 | 0.0190 | 0.0017 | 0.0230 | 0.0023 |
| 1 | 0.0179 | 0.0048 | 0.0215 | 0.0038 |
| 2 | 0.0111 | 0.0019 | 0.0204 | 0.0026 |
| 3 | 0.0114 | 0.0020 | 0.0194 | 0.0030 |
| 4 | 0.0124 | 0.0023 | 0.0225 | 0.0033 |
| 5 | 0.0122 | 0.0022 | 0.0175 | 0.0029 |
| 6 | 0.0112 | 0.0030 | 0.0170 | 0.0030 |
| 7 | 0.0089 | 0.0014 | 0.0165 | 0.0015 |
| 8 | 0.0095 | 0.0028 | 0.0170 | 0.0015 |
| 9 | 0.0087 | 0.0020 | 0.0150 | 0.0023 |
| 10 | 0.0089 | 0.0011 | 0.0153 | 0.0023 |
| 11 | 0.0075 | 0.0014 | 0.0145 | 0.0023 |
| 12 | 0.0079 | 0.0014 | 0.0148 | 0.0018 |
| 13 | 0.0090 | 0.0017 | 0.0149 | 0.0023 |
| 14 | 0.0077 | 0.0010 | 0.0137 | 0.0018 |
| 15 | 0.0094 | 0.0014 | 0.0128 | 0.0009 |
| 16 | 0.0112 | 0.0045 | 0.0137 | 0.0027 |
| 17 | 0.0090 | 0.0019 | 0.0120 | 0.0015 |
| 18 | 0.0078 | 0.0022 | 0.0121 | 0.0021 |
| 19 | 0.0089 | 0.0030 | 0.0111 | 0.0016 |
| 20 | 0.0102 | 0.0026 | 0.0126 | 0.0013 |
| 21 | 0.0090 | 0.0024 | 0.0111 | 0.0015 |
| 22 | 0.0072 | 0.0017 | 0.0116 | 0.0022 |
| 23 | 0.0076 | 0.0019 | 0.0122 | 0.0017 |
| 24 | 0.0078 | 0.0020 | 0.0106 | 0.0020 |
| 25 | 0.0079 | 0.0021 | 0.0113 | 0.0028 |
| 26 | 0.0073 | 0.0013 | 0.0108 | 0.0028 |
| 27 | 0.0078 | 0.0023 | 0.0102 | 0.0026 |
| 28 | 0.0080 | 0.0032 | 0.0114 | 0.0014 |
| 29 | 0.0064 | 0.0022 | 0.0095 | 0.0015 |
| 30 | 0.0070 | 0.0017 | 0.0096 | 0.0015 |
| 31 | 0.0074 | 0.0016 | 0.0102 | 0.0024 |

### OOD 检测（frozen 残差，p95 source 阈值）

| family | AUROC mean | AUROC std | threshold | source flag | target flag |
|---|---:|---:|---:|---:|---:|
| ridge | 0.5476 | 0.0943 | 0.0587 | 0.0500 | 0.0035 |
| mlp | 0.7200 | 0.0655 | 0.0183 | 0.0500 | 0.2418 |

### 边界

- In-distribution control: shift == source_var. The frozen source model still has source-pool bias; online TTT adapts to the individual target environment. P9's Ridge OOD gate showed little separation in this control; the MLP OOD gate is reported as-is and may still separate source-eval from target rows.

### 解读

- P9b reuses P9's generator with the same seed and call order, so the target stream and trajectory groups are identical to P9's; Ridge-TTT numbers should match P9 for the same config.
- The paired bootstrap tests MLP-TTT minus Ridge-TTT squared-error difference over the post-warmup tail, resampling trajectory groups.
- The offline oracle (Ridge or MLP fitted on all target rows) is an in-sample upper bound and not deployable.
- The OOD gate compares source-eval residuals to target-stream residuals of each frozen predictor at its p95 source threshold.
- All numbers are synthetic toy results; no statement about real Agent environments or real JEPA models.
