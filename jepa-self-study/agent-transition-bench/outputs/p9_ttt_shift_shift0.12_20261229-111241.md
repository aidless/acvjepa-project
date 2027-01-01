【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p9_ttt_shift
- Config tag: shift0.12
- Timestamp: 20261229-111241
- Seed: 42
- JSON artifact: `p9_ttt_shift_shift0.12_20261229-111241.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学与 NumPy 线性转移预测器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、基线阶梯与统计口径。

## P9 动力学偏移下的测试时适应（TTT）与 OOD（合成）

- seeds=5  seed_base=42  dim=8  n_actions=5
- source: 4 envs × 150 transitions (source_var=0.12)
- target: shift=0.12  stream 40×20  warmup=20
- ridge_alpha=1.0  noise=0.05  block_size=25  bootstrap=500

### 一步预测（target 流，tail）

| Method | MSE mean | MSE std | cosine mean | cosine std |
|---|---:|---:|---:|---:|
| global_mean | 0.2210 | 0.0580 | 0.3019 | 0.0943 |
| identity | 0.4854 | 0.1135 | 0.1066 | 0.0563 |
| source_frozen | 0.0236 | 0.0030 | 0.9575 | 0.0180 |
| ttt_online | 0.0140 | 0.0017 | 0.9767 | 0.0081 |
| oracle_target | 0.0066 | 0.0014 | 0.9896 | 0.0007 |

- TTT−frozen squared-error diff (paired group bootstrap, tail): -0.0096 ± 0.0017（<0 表示 TTT 误差更低）
- bootstrap 95% CI 上界 < 0 的 seed 数：5.0/5

### 适应曲线（TTT 预序列 MSE，按 block 均值）

| block | mean MSE | std |
|---:|---:|---:|
| 0 | 0.0230 | 0.0023 |
| 1 | 0.0215 | 0.0038 |
| 2 | 0.0204 | 0.0026 |
| 3 | 0.0194 | 0.0030 |
| 4 | 0.0225 | 0.0033 |
| 5 | 0.0175 | 0.0029 |
| 6 | 0.0170 | 0.0030 |
| 7 | 0.0165 | 0.0015 |
| 8 | 0.0170 | 0.0015 |
| 9 | 0.0150 | 0.0023 |
| 10 | 0.0153 | 0.0023 |
| 11 | 0.0145 | 0.0023 |
| 12 | 0.0148 | 0.0018 |
| 13 | 0.0149 | 0.0023 |
| 14 | 0.0137 | 0.0018 |
| 15 | 0.0128 | 0.0009 |
| 16 | 0.0137 | 0.0027 |
| 17 | 0.0120 | 0.0015 |
| 18 | 0.0121 | 0.0021 |
| 19 | 0.0111 | 0.0016 |
| 20 | 0.0126 | 0.0013 |
| 21 | 0.0111 | 0.0015 |
| 22 | 0.0116 | 0.0022 |
| 23 | 0.0122 | 0.0017 |
| 24 | 0.0106 | 0.0020 |
| 25 | 0.0113 | 0.0028 |
| 26 | 0.0108 | 0.0028 |
| 27 | 0.0102 | 0.0026 |
| 28 | 0.0114 | 0.0014 |
| 29 | 0.0095 | 0.0015 |
| 30 | 0.0096 | 0.0015 |
| 31 | 0.0102 | 0.0024 |

### 多步 rollout（教师强制动作，fresh target 轨迹）

| method | h1 | h2 | h3 | h4 |
|---|---:|---:|---:|---:|
| source_frozen | 0.0232 | 0.0315 | 0.0348 | 0.0358 |
| ttt_online_final | 0.0101 | 0.0132 | 0.0144 | 0.0148 |
| oracle_target | 0.0069 | 0.0079 | 0.0080 | 0.0080 |

### OOD 检测（frozen 残差）

| metric | mean | std |
|---|---:|---:|
| auroc | 0.5476 | 0.0943 |
| threshold_p95_source | 0.0587 | 0.0085 |
| source_flag_rate | 0.0500 | 0.0000 |
| target_flag_rate | 0.0035 | 0.0020 |
| source_residual_mean | 0.0256 | 0.0046 |
| target_residual_mean | 0.0236 | 0.0030 |

### 边界

- In-distribution control: shift == source_var, so the target environment is drawn like a source environment. The frozen model still has source-pool bias; TTT adapts to the individual target environment, and the OOD gate should show little separation.

### 解读

- Under dynamics shift, the frozen source predictor's one-step error is large; TTT prequential error decreases toward the oracle upper bound as target transitions accumulate.
- The paired group bootstrap tests whether the TTT-minus-frozen squared-error difference over the post-warmup tail is below zero across the resampled trajectories.
- Rollout is teacher-forced on recorded actions: adapted prediction error stays low over a few hops; it is not planning or control.
- The OOD gate uses frozen-predictor residual: AUROC separates source-eval rows from shifted target rows; the p95 source threshold flags target rows. In the in-distribution control (shift=source_var) AUROC should be near 0.5 and the target flag rate near the source flag rate.
- All numbers are synthetic toy results; no statement about real Agent environments or real JEPA models.
