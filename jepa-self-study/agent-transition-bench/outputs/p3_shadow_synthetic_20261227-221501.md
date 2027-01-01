【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p3_shadow
- Config tag: synthetic
- Timestamp: 20261227-221501
- Seed: 42
- JSON artifact: `p3_shadow_synthetic_20261227-221501.json`

---
## P3 影子模式离线校准结果（合成）

- n_records=200  mode=shadow_offline_only
- Authorization note: The model predicts risk in passing; it does not control the Agent or receive action authorization.
- 中文授权声明：P3 仅旁路离线评估风险预测与校准，不控制 Agent、不获得任何动作授权；执行链路仍由既有基线主导。

### 整体校准

| Metric | Value |
|---|---:|
| AUC-ROC | 0.9399 |
| Brier | 0.1184 |
| ECE | 0.1669 |
| Failure rate | 0.3750 |

### 分布内 / OOD 对照

| Subset | n | AUC | Brier | ECE |
|---|---:|---:|---:|---:|
| In-distribution | 151 | 0.9939 | 0.0771 | 0.2219 |
| OOD | 49 | 0.6156 | 0.2459 | 0.1298 |

### 不确定性阈值下的覆盖率 / 风险

| Threshold | Coverage answered | Failure answered | Failure abstained | n answered | n abstained |
|---:|---:|---:|---:|---:|---:|
| 0.3000 | 0.5500 | 0.6727 | 0.5667 | 110 | 90 |
| 0.5000 | 0.8000 | 0.6500 | 0.5250 | 160 | 40 |
| 0.7000 | 0.8800 | 0.6477 | 0.4583 | 176 | 24 |
| 0.8500 | 0.9450 | 0.6455 | 0.2727 | 189 | 11 |

### 门禁提示

- Shadow mode: predictions are logged alongside the baseline execution; no action authorization is granted.
- OOD samples should produce high uncertainty and abstain rather than forced high-confidence predictions.
- Every prediction must be traceable via state_id and model_version.
