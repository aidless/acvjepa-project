【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p2b_action_rollout
- Config tag: unseen_tool_synth
- Timestamp: 20261227-230402
- Seed: 42
- JSON artifact: `p2b_action_rollout_unseen_tool_synth_20261227-230402.json`

---
## P2b 动作条件轨迹 rollout 结果（合成）

- mode=`unseen_tool`  seeds=[42, 43, 44]  n_trajectories=120
- dim=16 horizon=4 actions=4 tools=4
- teacher_forced=True  closed_loop=False
- Rollout 语义：Dynamics prediction conditioned on the recorded action sequence; not autonomous planning, not control, not closed-loop execution.
- 特征宽度：state=16, action_feature=11 (blocks: name, tool, relation_type)

### 单步指标（原始空间，跨 seed mean/std）

| Method | MSE mean | MSE std | cosine mean | cosine std | hit@5 mean | hit@5 std |
|---|---:|---:|---:|---:|---:|---:|
| global_mean | 1.4433 | 0.2750 | 0.6448 | 0.0998 | 0.0414 | 0.0021 |
| identity | 0.6183 | 0.1050 | 0.7783 | 0.0116 | 0.6461 | 0.0294 |
| state_only_ridge | 0.5957 | 0.0982 | 0.7791 | 0.0458 | 0.4477 | 0.0643 |
| state_only_knn | 0.7913 | 0.1389 | 0.7478 | 0.0386 | 0.3281 | 0.0130 |
| action_ridge | 0.2879 | 0.0514 | 0.9054 | 0.0094 | 0.7769 | 0.0544 |
| action_knn | 0.6030 | 0.1171 | 0.8544 | 0.0083 | 0.4562 | 0.0333 |

### 配对 bootstrap：action_ridge − state_only_ridge（cosine）

- Unit: **trajectory**（主口径：整轨迹重采样；步骤在轨迹内相关）
- diff = 0.0957  CI95 = [0.0786, 0.1144]
- Auxiliary row-level: unit=row_auxiliary, diff=0.0957, CI=[0.0765, 0.1183]

### Teacher-forced rollout 曲线（跨 seed mean/std）

| Horizon | MSE mean | MSE std | cosine mean | mh@5 mean | path hit mean |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.1216 | 0.0126 | 0.9137 | 0.5858 | 1.0000 |
| 2 | 0.2996 | 0.0590 | 0.9062 | 0.5419 | 1.0000 |
| 3 | 0.5380 | 0.1054 | 0.9041 | 0.6373 | 0.9958 |
| 4 | 0.8112 | 0.1733 | 0.9027 | 0.6291 | 0.9958 |

### 未见类别边界

- Unseen tool: its tool one-hot block is all-zero at test time. The action-conditioned model cannot recover the unseen tool effect; degradation toward state-only behavior on this split is an expected boundary, not a hidden defect.

### 解读

- Synthetic trajectories carry a persistent state component plus an identifiable action transition vector.
- On the random split the action-conditioned Ridge should beat the state-only Ridge; paired trajectory bootstrap CI supports or rejects the gain.
- One-hot encoders have no mechanism to generalize to unseen action/tool categories; held-out splits expose this coverage boundary.
- Teacher-forced rollout conditions on recorded actions; it does not select actions or execute a closed loop.
