【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p2b_action_rollout
- Config tag: held_out_action_synth
- Timestamp: 20261227-221540
- Seed: 42
- JSON artifact: `p2b_action_rollout_held_out_action_synth_20261227-221540.json`

---
## P2b 动作条件轨迹 rollout 结果（合成）

- mode=`held_out_action`  seeds=[42, 43, 44]  n_trajectories=120
- dim=16 horizon=4 actions=4 tools=4
- teacher_forced=True  closed_loop=False
- Rollout 语义：Dynamics prediction conditioned on the recorded action sequence; not autonomous planning, not control, not closed-loop execution.
- 特征宽度：state=16, action_feature=10 (blocks: name, tool, relation_type)

### 单步指标（原始空间，跨 seed mean/std）

| Method | MSE mean | MSE std | cosine mean | cosine std | hit@5 mean | hit@5 std |
|---|---:|---:|---:|---:|---:|---:|
| global_mean | 1.5024 | 0.3349 | 0.6262 | 0.0582 | 0.0438 | 0.0033 |
| identity | 0.6184 | 0.1587 | 0.7604 | 0.0220 | 0.6871 | 0.0317 |
| state_only_ridge | 0.6743 | 0.1790 | 0.7402 | 0.0371 | 0.4331 | 0.0427 |
| state_only_knn | 0.8254 | 0.1516 | 0.7195 | 0.0307 | 0.3268 | 0.0397 |
| action_ridge | 0.5298 | 0.1577 | 0.8058 | 0.0293 | 0.6316 | 0.0297 |
| action_knn | 0.8057 | 0.1010 | 0.7732 | 0.0305 | 0.3438 | 0.0268 |

### 配对 bootstrap：action_ridge − state_only_ridge（cosine）

- Unit: **trajectory**（主口径：整轨迹重采样；步骤在轨迹内相关）
- diff = 0.0655  CI95 = [0.0489, 0.0822]
- Auxiliary row-level: unit=row_auxiliary, diff=0.0655, CI=[0.0468, 0.0839]

### Teacher-forced rollout 曲线（跨 seed mean/std）

| Horizon | MSE mean | MSE std | cosine mean | mh@5 mean | path hit mean |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.2163 | 0.0528 | 0.8311 | 0.5975 | 0.9180 |
| 2 | 0.5296 | 0.1468 | 0.8263 | 0.3242 | 0.8551 |
| 3 | 0.9662 | 0.3428 | 0.8322 | 0.4250 | 0.8338 |
| 4 | 1.3687 | 0.4810 | 0.8391 | 0.6135 | 0.8208 |

### 未见类别边界

- Held-out action: its name one-hot block is all-zero at test time. The action-conditioned model cannot invent the unseen action effect; its performance falling back toward the state-only baseline is an expected coverage boundary, reported here without masking.

### 解读

- Synthetic trajectories carry a persistent state component plus an identifiable action transition vector.
- On the random split the action-conditioned Ridge should beat the state-only Ridge; paired trajectory bootstrap CI supports or rejects the gain.
- One-hot encoders have no mechanism to generalize to unseen action/tool categories; held-out splits expose this coverage boundary.
- Teacher-forced rollout conditions on recorded actions; it does not select actions or execute a closed loop.
