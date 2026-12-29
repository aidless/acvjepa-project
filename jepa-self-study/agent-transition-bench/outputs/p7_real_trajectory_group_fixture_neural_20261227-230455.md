【内置夹具实验】本报告使用 atb 包内合成夹具行；不是真实 Agent 轨迹、真实嵌入或已训练模型。指标仅用于校验离线接入管线与基线行为。

- Data source: built_in_fixture
- Stage: p7_real_trajectory
- Config tag: group_fixture_neural
- Timestamp: 20261227-230455
- Seed: 2
- JSON artifact: `p7_real_trajectory_group_fixture_neural_20261227-230455.json`

---
## P7 真实轨迹接入层（夹具 / 离线 JSONL）

### 数据清单
- 轨迹数：3；向量行：7；标签行：0；丢弃行：3
- 向量维度：4
- 动作词表：name 2 / tool 2 / relation 2（特征宽 6）
- 未见类别计数：action 2，tool 2（全零块，不编造类别）
- 丢弃原因分布：
  - `bad_json`: 1
  - `missing_next_vector`: 1
  - `dimension_mismatch`: 1
- 切分模式：group（轨迹不跨边：True）

### 单步基线（mean±std，跨 seeds）

| 方法 | MSE | cosine | hit@5 |
|---|---:|---:|---:|
| action_knn | 1.0859 ± 0.0000 | -0.0792 ± 0.0000 | 1.0000 ± 0.0000 |
| action_ridge | 0.8132 ± 0.0000 | 0.3963 ± 0.0000 | 1.0000 ± 0.0000 |
| global_mean | 1.0859 ± 0.0000 | -0.0792 ± 0.0000 | 1.0000 ± 0.0000 |
| identity | 1.9359 ± 0.0000 | -0.1492 ± 0.0000 | 1.0000 ± 0.0000 |
| state_only_knn | 1.0859 ± 0.0000 | -0.0792 ± 0.0000 | 1.0000 ± 0.0000 |
| state_only_ridge | 4.0255 ± 0.0000 | 0.2549 ± 0.0000 | 1.0000 ± 0.0000 |

### Teacher-forced rollout 曲线

| horizon | MSE | cosine | multi-hop hit@5 | path hit rate |
|---:|---:|---:|---:|---:|
| 1 | 1.1707 | 0.2786 | 1.0000 | 0.0000 |
| 2 | 0.4085 | 0.0024 | 1.0000 | 0.0000 |

### 配对 bootstrap（action_ridge − state_only_ridge，cosine）
- 单位：trajectory；diff=0.1414；95% CI=[0.1414, 0.1414]

### 标签统计
- 标签行：7；成功率：0.8571；reward mean=0.3429 std=0.1678
- label_only_world_model_trained=False：Scalar reward/success statistics only; no state transition model or world model is trained from label-only data.

### 可选神经路径（P5 风格 mini encoder / predictor）
| Metric | mean | std |
|---|---:|---:|
| train_loss_tail | 0.0029 | 0.0000 |
| mse | 0.6074 | 0.0000 |
| cosine | 0.1293 | 0.0000 |
| var_ratio | 1.0963 | 0.0000 |
| eff_rank | 1.0000 | 0.0000 |
| probe_r2 | -0.4860 | 0.0000 |
| hit_at_5 | 1.0000 | 0.0000 |

### 边界与说明
- Teacher-forced rollout feeds recorded actions; this is not autonomous planning or closed-loop control (closed_loop=false).
- Action one-hot vocabulary is fitted on training trajectories only; unseen test categories produce an all-zero block and are counted explicitly.
- Built-in fixture rows are synthetic and must not be reported as real Agent trajectories.
- No external model, network call, or local embedding inference occurs.