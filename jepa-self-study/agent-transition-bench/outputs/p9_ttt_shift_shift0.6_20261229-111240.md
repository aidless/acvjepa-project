【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p9_ttt_shift
- Config tag: shift0.6
- Timestamp: 20261229-111240
- Seed: 42
- JSON artifact: `p9_ttt_shift_shift0.6_20261229-111240.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学与 NumPy 线性转移预测器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、基线阶梯与统计口径。

## P9 动力学偏移下的测试时适应（TTT）与 OOD（合成）

- seeds=5  seed_base=42  dim=8  n_actions=5
- source: 4 envs × 150 transitions (source_var=0.12)
- target: shift=0.6  stream 40×20  warmup=20
- ridge_alpha=1.0  noise=0.05  block_size=25  bootstrap=500

### 一步预测（target 流，tail）

| Method | MSE mean | MSE std | cosine mean | cosine std |
|---|---:|---:|---:|---:|
| global_mean | 0.3468 | 0.0510 | 0.1757 | 0.1052 |
| identity | 0.7123 | 0.1324 | 0.0634 | 0.0882 |
| source_frozen | 0.1711 | 0.0270 | 0.6852 | 0.0948 |
| ttt_online | 0.0781 | 0.0099 | 0.8812 | 0.0298 |
| oracle_target | 0.0119 | 0.0032 | 0.9872 | 0.0021 |

- TTT−frozen squared-error diff (paired group bootstrap, tail): -0.0931 ± 0.0175（<0 表示 TTT 误差更低）
- bootstrap 95% CI 上界 < 0 的 seed 数：5.0/5

### 适应曲线（TTT 预序列 MSE，按 block 均值）

| block | mean MSE | std |
|---:|---:|---:|
| 0 | 0.1607 | 0.0266 |
| 1 | 0.1587 | 0.0142 |
| 2 | 0.1464 | 0.0261 |
| 3 | 0.1281 | 0.0189 |
| 4 | 0.1273 | 0.0168 |
| 5 | 0.1162 | 0.0224 |
| 6 | 0.1144 | 0.0198 |
| 7 | 0.1067 | 0.0261 |
| 8 | 0.0973 | 0.0060 |
| 9 | 0.0956 | 0.0131 |
| 10 | 0.0920 | 0.0190 |
| 11 | 0.0819 | 0.0145 |
| 12 | 0.0841 | 0.0137 |
| 13 | 0.0803 | 0.0189 |
| 14 | 0.0714 | 0.0069 |
| 15 | 0.0717 | 0.0074 |
| 16 | 0.0684 | 0.0097 |
| 17 | 0.0655 | 0.0076 |
| 18 | 0.0668 | 0.0100 |
| 19 | 0.0574 | 0.0085 |
| 20 | 0.0567 | 0.0065 |
| 21 | 0.0561 | 0.0085 |
| 22 | 0.0488 | 0.0050 |
| 23 | 0.0527 | 0.0045 |
| 24 | 0.0462 | 0.0077 |
| 25 | 0.0495 | 0.0060 |
| 26 | 0.0512 | 0.0052 |
| 27 | 0.0466 | 0.0035 |
| 28 | 0.0457 | 0.0041 |
| 29 | 0.0433 | 0.0054 |
| 30 | 0.0394 | 0.0034 |
| 31 | 0.0401 | 0.0049 |

### 多步 rollout（教师强制动作，fresh target 轨迹）

| method | h1 | h2 | h3 | h4 |
|---|---:|---:|---:|---:|
| source_frozen | 0.1724 | 0.2127 | 0.2210 | 0.2225 |
| ttt_online_final | 0.0420 | 0.0519 | 0.0538 | 0.0543 |
| oracle_target | 0.0124 | 0.0140 | 0.0140 | 0.0141 |

### OOD 检测（frozen 残差）

| metric | mean | std |
|---|---:|---:|
| auroc | 0.9893 | 0.0087 |
| threshold_p95_source | 0.0587 | 0.0085 |
| source_flag_rate | 0.0500 | 0.0000 |
| target_flag_rate | 0.9793 | 0.0332 |
| source_residual_mean | 0.0256 | 0.0046 |
| target_residual_mean | 0.1711 | 0.0270 |

### 边界

- Dynamics shift: target action effects are drawn with scale `shift` around the same base effect table. Frozen source Ridge is biased on the target; online TTT updates its sufficient statistics with observed target transitions (prequential: predict, then observe). The oracle target Ridge is an in-sample upper bound, not deployable.

### 解读

- Under dynamics shift, the frozen source predictor's one-step error is large; TTT prequential error decreases toward the oracle upper bound as target transitions accumulate.
- The paired group bootstrap tests whether the TTT-minus-frozen squared-error difference over the post-warmup tail is below zero across the resampled trajectories.
- Rollout is teacher-forced on recorded actions: adapted prediction error stays low over a few hops; it is not planning or control.
- The OOD gate uses frozen-predictor residual: AUROC separates source-eval rows from shifted target rows; the p95 source threshold flags target rows. In the in-distribution control (shift=source_var) AUROC should be near 0.5 and the target flag rate near the source flag rate.
- All numbers are synthetic toy results; no statement about real Agent environments or real JEPA models.
