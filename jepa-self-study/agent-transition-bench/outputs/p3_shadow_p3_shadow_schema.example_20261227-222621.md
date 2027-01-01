【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p3_shadow
- Config tag: p3_shadow_schema.example
- Timestamp: 20261227-222621
- Seed: 42
- JSON artifact: `p3_shadow_p3_shadow_schema.example_20261227-222621.json`

---
## P3 影子模式离线校准结果（合成）

- n_records=4  mode=shadow_offline_only
- Authorization note: The model predicts risk in passing; it does not control the Agent or receive action authorization.
- 中文授权声明：P3 仅旁路离线评估风险预测与校准，不控制 Agent、不获得任何动作授权；执行链路仍由既有基线主导。

### 整体校准

| Metric | Value |
|---|---:|
| AUC-ROC | 1.0000 |
| Brier | 0.1483 |
| ECE | 0.3700 |
| Failure rate | 0.5000 |

### 分布内 / OOD 对照

| Subset | n | AUC | Brier | ECE |
|---|---:|---:|---:|---:|
| In-distribution | 2 | 1.0000 | 0.0754 | 0.2700 |
| OOD | 2 | 1.0000 | 0.2213 | 0.4700 |

### 不确定性阈值下的覆盖率 / 风险

| Threshold | Coverage answered | Failure answered | Failure abstained | n answered | n abstained |
|---:|---:|---:|---:|---:|---:|
| 0.3000 | 0.2500 | 1.0000 | 0.3333 | 1 | 3 |
| 0.5000 | 0.5000 | 0.5000 | 0.5000 | 2 | 2 |
| 0.7000 | 0.5000 | 0.5000 | 0.5000 | 2 | 2 |
| 0.8500 | 1.0000 | 0.5000 | NaN | 4 | 0 |

### 门禁提示

- Shadow mode: predictions are logged alongside the baseline execution; no action authorization is granted.
- OOD samples should produce high uncertainty and abstain rather than forced high-confidence predictions.
- Every prediction must be traceable via state_id and model_version.
