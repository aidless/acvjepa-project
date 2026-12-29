【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p2b_action_rollout
- Config tag: random_synth
- Timestamp: 20261227-221426
- Seed: 42
- JSON artifact: `p2b_action_rollout_random_synth_20261227-221426.json`

---
## P2b 动作条件轨迹 rollout 结果（合成）

- mode=`random`  seeds=[42, 43, 44]  n_trajectories=120
- dim=16 horizon=4 actions=4 tools=4
- teacher_forced=True  closed_loop=False
- Rollout 语义：Dynamics prediction conditioned on the recorded action sequence; not autonomous planning, not control, not closed-loop execution.
- 特征宽度：state=16, action_feature=12 (blocks: name, tool, relation_type)

### 单步指标（原始空间，跨 seed mean/std）

| Method | MSE mean | MSE std | cosine mean | cosine std | hit@5 mean | hit@5 std |
|---|---:|---:|---:|---:|---:|---:|
| global_mean | 1.3145 | 0.2904 | 0.6905 | 0.0683 | 0.0417 | 0.0000 |
| identity | 0.5797 | 0.1274 | 0.7903 | 0.0311 | 0.6083 | 0.0540 |
| state_only_ridge | 0.4553 | 0.1210 | 0.8432 | 0.0315 | 0.4722 | 0.0314 |
| state_only_knn | 0.6825 | 0.1669 | 0.8036 | 0.0366 | 0.2917 | 0.0180 |
| action_ridge | 0.0109 | 0.0005 | 0.9965 | 0.0004 | 1.0000 | 0.0000 |
| action_knn | 0.4336 | 0.1246 | 0.9199 | 0.0218 | 0.7000 | 0.0476 |

### 配对 bootstrap：action_ridge − state_only_ridge（cosine）

- Unit: **trajectory**（主口径：整轨迹重采样；步骤在轨迹内相关）
- diff = 0.1259  CI95 = [0.1137, 0.1388]
- Auxiliary row-level: unit=row_auxiliary, diff=0.1259, CI=[0.1065, 0.1455]

### Teacher-forced rollout 曲线（跨 seed mean/std）

| Horizon | MSE mean | MSE std | cosine mean | mh@5 mean | path hit mean |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0105 | 0.0002 | 0.9929 | 1.0000 | 1.0000 |
| 2 | 0.0215 | 0.0007 | 0.9931 | 1.0000 | 1.0000 |
| 3 | 0.0331 | 0.0007 | 0.9940 | 1.0000 | 1.0000 |
| 4 | 0.0456 | 0.0015 | 0.9945 | 1.0000 | 1.0000 |

### 解读

- Synthetic trajectories carry a persistent state component plus an identifiable action transition vector.
- On the random split the action-conditioned Ridge should beat the state-only Ridge; paired trajectory bootstrap CI supports or rejects the gain.
- One-hot encoders have no mechanism to generalize to unseen action/tool categories; held-out splits expose this coverage boundary.
- Teacher-forced rollout conditions on recorded actions; it does not select actions or execute a closed loop.
