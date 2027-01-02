【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p9c_ood_calibration
- Config tag: shift0.12
- Timestamp: 20261229-120609
- Seed: 42
- JSON artifact: `p9c_ood_calibration_shift0.12_20261229-120609.json`

---
【合成玩具实验】本报告由 atb 包内合成动力学、NumPy 线性 Ridge 与手写小 MLP 生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 世界模型，也不代表任何真实环境中的测试时适应。指标仅用于验证离线评测管线、有监督/在线适应对照与统计口径。

## P9c OOD 校准诊断：同一环境池 vs 留一环境（合成）

- seeds=5  seed_base=42  dim=8  n_actions=5  source_var=0.12  shift=0.12
- source: 4 envs × 150 train / 100 eval transitions; target stream 40×20
- mlp: hidden=32  steps=400  batch=64  lr=0.02  clip=5.0

### 阈值与标记率（5 种子均值 ± 标准差）

| model | AUROC | pooled thr | LOEO thr | LOEO/pooled | target flag pooled | target flag LOEO | source eval flag LOEO |
|---|---:|---:|---:|---:|---:|---:|---:|
| ridge | 0.5476 | 0.0587 | 0.0662 | 1.1289 | 0.0035 | 0.0025 | 0.0400 |
| mlp | 0.7200 | 0.0183 | 0.0286 | 1.5626 | 0.2418 | 0.0423 | 0.0055 |

### 残差均值

| model | pooled source eval | LOEO source | target |
|---|---:|---:|---:|
| ridge | 0.0256 | 0.0307 | 0.0236 |
| mlp | 0.0086 | 0.0132 | 0.0137 |

### 解读与边界

- AUROC 是秩统计量，对残差的任意单调校准不变；校准只能改变阈值与标记率。
- `pooled_source_eval` 阈值来自完整源模型在已见源环境上的留出行；`leave_one_env_out` 阈值来自在未见源环境上评估的模型，更接近目标新环境的误差分布。
- 该诊断只衡量残差门禁校准，不改变 P9/P9b 的 TTT 结果；合成玩具，不能外推到真实环境。
