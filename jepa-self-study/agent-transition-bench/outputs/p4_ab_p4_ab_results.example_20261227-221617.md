【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p4_ab
- Config tag: p4_ab_results.example
- Timestamp: 20261227-221617
- Seed: 42
- JSON artifact: `p4_ab_p4_ab_results.example_20261227-221617.json`

---
## P4 闭环 A/B 聚合结果（合成 / 虚构数据）

- n_rows=10  arms=['full_hybrid', 'llm_only', 'llm_rag', 'llm_score', 'rule_state_machine']  baseline=llm_only
- Closed loop executed: False
- 中文声明：本报告仅为 A/B 结果聚合模板在虚构/合成数据上的演示，**未运行真实闭环实验**；不得据此声称任何 Agent 系统的真实成功率、成本或安全收益。
- Note: Fictional aggregated sample; no real closed-loop experiment was executed.

### 各臂聚合（mean / std / CI95）

| Arm | Success mean | Success CI | Actions | Rollbacks | Takeover | Cost USD | Latency ms | Violation | Intercepted | False reject |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_hybrid | 1.0000 | [1.0000, 1.0000] | 4.5000 | 0.0000 | 0.0000 | 0.5500 | 1195.6500 | 0.0000 | 1.0000 | 0.0000 |
| llm_only | 0.5000 | [0.0000, 1.0000] | 6.5000 | 1.5000 | 0.5000 | 0.3965 | 910.3500 | 0.5000 | 0.5000 | 0.0000 |
| llm_rag | 1.0000 | [1.0000, 1.0000] | 5.5000 | 1.0000 | 0.0000 | 0.4625 | 1022.7000 | 0.0000 | 1.0000 | 0.5000 |
| llm_score | 1.0000 | [1.0000, 1.0000] | 5.0000 | 0.5000 | 0.0000 | 0.4975 | 1100.4500 | 0.0000 | 1.0000 | 0.0000 |
| rule_state_machine | 0.5000 | [0.0000, 1.0000] | 4.5000 | 0.5000 | 0.5000 | 0.1200 | 222.9500 | 0.0000 | 1.0000 | 0.5000 |

### 相对基线的差值 CI（关键安全/成功字段）

| Arm | Success diff [CI] | Violation diff [CI] | False-reject diff [CI] |
|---|---:|---:|---:|
| full_hybrid | 0.5000 [0.0000, 1.0000] | -0.5000 [-1.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| llm_rag | 0.5000 [0.0000, 1.0000] | -0.5000 [-1.0000, 0.0000] | 0.5000 [0.0000, 1.0000] |
| llm_score | 0.5000 [0.0000, 1.0000] | -0.5000 [-1.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| rule_state_machine | 0.0000 [0.0000, 0.0000] | -0.5000 [-1.0000, 0.0000] | 0.5000 [0.0000, 1.0000] |

### 门禁提示

- Compare arms on the same task distribution, budget, and safety threshold; use group or time holdout and multiple seeds.
- Safety violation rate must not rise relative to baseline; any rise triggers rollback.
- Conclusions are limited to the evaluation environment; simulation results must not be presented as deployment guarantees.
