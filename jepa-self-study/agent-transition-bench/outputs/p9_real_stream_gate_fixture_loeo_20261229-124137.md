# P9 真实迁移流门禁（built_in_synthetic_fixture）

- synthetic: `True`；closed_loop: `False`
- overall_status: **PASS**；exit_code: `0`
- 记录数: 188；丢弃: 0；维度: [8]
- 各角色行数: {'source_train': 40, 'source_cal': 40, 'target_stream': 72, 'target_eval': 36}
- 各角色轨迹数: {'source_train': 4, 'source_cal': 4, 'target_stream': 6, 'target_eval': 3}
- 动作词表（仅 source_train）: ['click', 'scroll', 'search', 'submit']
- 复现: `python3 -m atb.p9_real_stream --fixture  --calibration loeo --out-dir outputs`

## 检查

| 检查 | 状态 | 证据 |
|---|---|---|
| data.roles | **PASS** | 四类角色均有有效记录。 |
| data.invalid_rows | **PASS** | 没有无效行。 |
| data.dimension_consistent | **PASS** | 检测到维度 [8]。 |
| data.duplicate_step_keys | **PASS** | 无重复步骤键。 |
| data.step_order | **PASS** | 所有轨迹步序递增。 |
| data.split_leakage | **PASS** | 无轨迹或环境重叠。 |
| data.sample_size | **PASS** | 各角色样本量达标。 |
| data.unseen_actions | **PASS** | 各角色未见动作比例均未超阈值。 |
| data.calibration | **PASS** | calibration=loeo；source_cal 环境=['src-env-0', 'src-env-1']。 |
| eval.ttt_improvement | **PASS** | tail 52 行；frozen=0.1213, TTT=0.0421, diff 95% CI=[-0.0895, -0.0686] |
| eval.ood_separation | **PASS** | AUROC=0.9969, source_flag=0.0500, target_flag=1.0000 |
| eval.target_eval_adaptation | **PASS** | n=36, frozen=0.1183, adapted=0.0262, diff 95% CI=[-0.0967, -0.0896] |

## 指标

| OOD 指标 | 值 |
|---|---:|
| AUROC | 0.9969 |
| threshold_p95_source | 0.0501 |
| threshold_source | leave_one_env_out |
| pooled_threshold_p95 | 0.0417 |
| source_flag_rate | 0.0500 |
| target_flag_rate | 1.0000 |

| target_stream TTT | 值 |
|---|---:|
| frozen_mse_tail | 0.1213 |
| ttt_mse_tail | 0.0421 |

| target_eval | 值 |
|---|---:|
| frozen_mse | 0.1183 |
| adapted_mse | 0.0262 |
| frozen_cosine | 0.8313 |
| adapted_cosine | 0.9731 |

## 阈值说明

默认 min_rows / min_trajectories / min_ood_auroc / min_target_flag_rate 均为教学或 CI 占位阈值，需按真实数据与任务校准；通过合成 fixture 只证明管线可运行，不构成真实环境证据。

## 协议边界

- 只消费预计算向量；不调用外部模型，不生成嵌入。
- teacher-forced 仅用于单步评估；不选动作、不控制 Agent、不执行闭环。
- `target_stream` 按轨迹首次出现顺序 + step 排序后预序列更新；先预测再观察，不读取未来行。
- 合成 fixture 只证明管线可运行；真实结论需真实流数据与校准阈值。
