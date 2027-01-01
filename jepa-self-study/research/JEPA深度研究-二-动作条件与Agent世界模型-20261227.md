# JEPA 深度研究（二）：动作条件、文本 Agent 与世界模型评测边界

> 接续《JEPA深度研究-记忆预测与Agent评测-20261227.md》。  
> 本轮时间：2026-12-27。  
> 重点：从“JEPA 能不能预测记忆”推进到“动作/关系条件、跨环境泛化、多步 rollout、规划器动作空间和测试时适应”。

---

## 0. 本轮结论

1. **JEPA 记忆预测失败的核心不是“向量预测”本身，而是缺少可识别的动作/关系条件。**  
   当下一状态由当前状态和动作共同决定，而模型只看到当前状态时，它只能学习多个动作分支的平均结果；这个平均向量可能在 cosine 上看起来不错，但无法支持正确检索或规划。

2. **文本 Agent 已经出现直接相关的 JEPA 实验，但结果同时展示了潜力和严格边界。**  
   Agentic-JEPA 在 10 个训练环境中达到 100% 成功率和接近 oracle 的规划效率，但在 7 个未见环境中为 0%；三步 rollout 也使成功率从 100% 降到 40%。这说明单步潜在预测不等于跨环境世界模型。

3. **2026 年的 JEPA 世界模型研究正在从“防坍塌技巧”转向“动作空间、规划分布和测试时适应”。**  
   LeWorldModel 用预测损失 + SIGReg 从像素端到端训练；Skill-JEPA 指出规划器采样的原始动作可能不在模型训练分布内；JEPA-TTT 则在部署后用真实观测持续更新预测器。

4. **对软件 Agent / LLM 评测最有价值的不是照搬视频 JEPA，而是建立“状态—动作—工具结果—下一状态—任务成功”的可审计转移模型。**  
   动作、工具名、参数、关系类型、前置条件和环境版本必须进入模型；评测必须按用户、会话、任务、环境和时间分组，不能只做随机 pair split。

5. **SIGReg/各向同性高斯不是新的万能解。**  
   2026 年预印本《LeJEPA Features Are Not Isotropic, and Should Not Be》指出 SIGReg 在实践中可能无法充分区分低秩坍塌，且各向同性高斯与表示对齐目标存在冲突。选型时应把 SIGReg、VICReg、EMA、stop-gradient、动作条件和下游任务指标放在同一消融矩阵中比较。

---

## 1. 合成对照实验：动作条件为什么重要

同目录新增 `jepa_action_conditioning_experiment.py`，只依赖 NumPy，用于隔离一个简单事实：

- 当前状态 \(x_t\) 包含持续方向和状态噪声；
- 下一状态 \(x_{t+1}=x_t+v_{a_t}+\epsilon_t\)；
- 动作 \(a_t\) 决定不同的转移向量 \(v_{a_t}\)；
- 对比全局均值、identity、动作均值、仅状态 Ridge、状态+动作 Ridge。

这不是真实 JEPA 训练，也不证明大模型有效；它是一个可复现的“可识别性冒烟测试”。

### 1.1 随机样本划分：动作在训练和测试中都出现

5 个随机种子，每种子 2048 个样本、64 维、4 个动作；测试比例 20%。

| 方法 | MSE ↓ | cosine ↑ | hit@5 ↑ |
|---|---:|---:|---:|
| global mean | 0.5928 | 0.4898 | 0.0122 |
| identity | 0.6986 | 0.3250 | 0.7389 |
| action mean | 0.0771 | 0.9487 | 0.0489 |
| source-only Ridge | 0.5478 | 0.5466 | 0.3961 |
| **action-conditioned Ridge** | **0.0149** | **0.9903** | **1.0000** |

解读：

- 仅看状态的 Ridge 能恢复一部分持续状态结构，但无法知道动作分支；
- 动作均值虽然忽略状态差异，却能抓住主要动作效应，因此 cosine 很高；
- 状态+动作模型同时利用持续状态和动作效应，MSE 与 cosine 都显著改善；
- hit@5 达到 1.0 是因为合成数据噪声小、候选库只有测试集目标；它只说明在该候选库内可检索，不代表真实 Agent 任务成功率。

### 1.2 动作留出划分：未见动作不能靠 one-hot 凭空恢复

训练时只出现前 3 个动作，测试第 4 个动作。

| 方法 | MSE ↓ | cosine ↑ | hit@5 ↑ |
|---|---:|---:|---:|
| global mean | 0.9396 | 0.0296 | 0.0099 |
| identity | 0.6183 | 0.3485 | 1.0000 |
| action mean | 0.9396 | 0.0296 | 0.0099 |
| source-only Ridge | 0.8947 | 0.1531 | 0.7711 |
| action-conditioned Ridge | 0.8760 | 0.1580 | 0.7958 |

解读：

- one-hot 动作模型对未见动作没有可学习的动作向量，因此只能退回到状态预测；
- identity 的 hit@5 为 1.0，是因为同一测试动作下所有目标共享相近动作偏移，候选库又只包含该动作样本；这说明 **hit@k 可能被候选库构成和共享动作饱和，不能单独作为世界模型能力证据**；
- 要泛化到新动作，需要动作语义编码、连续动作参数、工具 schema、关系类型或跨环境等价动作对齐，而不是只给一个离散 ID。

### 1.3 复现命令

```bash
python3 jepa_action_conditioning_experiment.py \
  --seeds 5 \
  --n 2048 \
  --dim 64 \
  --actions 4 \
  --output action_conditioning_results.json
```

输出文件：`action_conditioning_results.json`，包含每个种子、随机划分、动作留出划分和聚合均值/标准差。

---

## 2. 文本 Agent 方向：Agentic-JEPA 的直接证据

Agentic-JEPA 使用 decoder-only LLM 作为状态和动作编码器，轻量 Transformer 预测器把 `(state, action)` 映射到下一状态 embedding，并用 EMA 目标编码器防坍塌；推理时通过预测结果与目标 embedding 的 cosine 相似度给候选动作打分。

论文报告的受控基准包含 17 个文本环境，分为线性、分支和随机转移；10 个环境训练，7 个环境完全留出测试。

### 2.1 关键结果

| 划分 | JEPA k=1 | 随机基线 | GreedyText | oracle |
|---|---:|---:|---:|---:|
| 10 个训练环境内 | **100% 成功**；平均效率 0.887 | 89.2%；效率 0.190 | 49.8%；效率 0.086 | 100%；效率 0.990 |
| 7 个未见环境 | **0% 成功** | 90.6%；效率 0.199 | 34.9%；效率 0.054 | 100%；效率 0.988 |

多步 rollout 中，k=1 为 100%，k=3 降到 40%。作者解释为：预测器只在单步转移上训练，自回归 rollout 会进入训练时未覆盖的潜在区域，误差逐步累积。

### 2.2 两个泛化条件

论文把跨环境迁移形式化为两个必要条件：

1. **Encoder coverage（编码器覆盖）**：测试状态必须落在训练潜在分布的支持集内；
2. **Structural alignment（结构对齐）**：预测器必须学习由状态和动作内容决定的转移规律，而不是记住“环境 ID → 下一个状态”。

论文的 t-SNE 观察是：编码器按环境身份形成紧凑簇，未见环境形成不相交簇，因此没有满足覆盖和结构对齐。

### 2.3 对软件 Agent 的迁移含义

- 不能把同一套 embedding 预测器直接跨用户、跨业务系统、跨工具版本使用；
- 训练集必须覆盖动作语义、工具参数、页面状态和错误恢复路径；
- 环境级留出比随机轨迹留出更能检验泛化；
- 多步规划必须训练或评估多步 rollout，不能只报单步 embedding 误差；
- 对 LLM Agent，JEPA 更适合作为“局部后果预测器/风险评分器”，而不是替代 LLM 的任务理解和工具选择。

证据等级：**2026 年预印本，论文称代码、环境和轨迹公开；本次未定位并核验稳定代码仓库，引用前应检查官方仓库、许可证和复现脚本。**

来源：`https://www.franrodrigo.es/papers/agentic-jepa-a-self-supervised-world-model-for-planning-in-text-based-agent.pdf`

---

## 3. 像素世界模型方向：LeWorldModel 的简化与限制

LeWorldModel（LeWM）把 JEPA 用于离线像素轨迹：

\[
z_t=enc_\theta(o_t),\qquad \hat z_{t+1}=pred_\phi(z_t,a_t)
\]

训练目标只有两项：

\[
\mathcal L_{\mathrm{LeWM}}
=
\|\hat z_{t+1}-z_{t+1}\|_2^2
+\lambda\,\mathrm{SIGReg}(Z)
\]

论文称其约 15M 参数，可在单 GPU 数小时训练；默认使用 1024 个随机投影、\(\lambda=0.1\)，不使用 stop-gradient、EMA 或预训练编码器。规划时在潜在空间中 rollout 候选动作序列，以最终潜在状态与目标 embedding 的距离优化动作。

论文报告 PushT、Reacher、OGBench-Cube、Two-Room 等任务上的规划结果，并声称规划速度相对 DINO-WM 最高约 48 倍。但它也明确指出：在 Two-Room 这类低内在维度、低多样性环境中，强制高维各向同性高斯可能不合适，SIGReg 会损害表示结构。

### 3.1 可借鉴点

- 对软件 Agent，可把“像素观测”替换为结构化状态快照：DOM/UI 树、API 响应、数据库版本、工具返回、权限态和错误码；
- 预测损失之外，应加入可解释事实损失，例如订单是否创建、表单是否提交、权限是否变更；
- 潜在距离只能作为规划代价的一部分，不能替代工具成功、业务规则和安全约束；
- 低维确定性系统优先使用状态机或规则转移，不必强行训练高维世界模型。

来源：`https://arxiv.org/pdf/2603.19312v1`

---

## 4. 规划器动作空间：Skill-JEPA 的启发

Skill-JEPA 指出现有 JEPA 世界模型的一个常见错配：

- 模型在真实轨迹的结构化、状态依赖动作上训练；
- CEM/MPPI 等规划器常从高斯分布采样原始动作；
- 大量候选动作落在模型训练分布之外，预测不可靠；
- 目标越远，误差累积越严重。

它用一个状态条件 VAE 把短动作序列编码为潜在 skill，再让世界模型预测 skill 的后果；规划器从同一个高斯先验搜索 skill。论文报告：80 步目标的平均成功率从原始动作的 42% 提升到 62%；AntMaze 两个迷宫格距离的成功率从 0.4% 提升到 38%。

### 4.1 对 Agent 工具调用的映射

软件 Agent 中对应的“动作空间错配”是：

- 模型训练时看到的是合法工具名、合法参数和真实业务状态；
- 规划器或 LLM 可能生成不存在的工具、错误参数、过期资源 ID 或违反前置条件的调用；
- 如果直接用潜在预测给这些非法动作打分，模型可能给出乐观但无意义的结果。

因此应增加：

1. **动作 DSL / JSON Schema 校验**：工具名、参数类型、必填字段、枚举值；
2. **前置条件检查**：登录态、权限、资源存在性、事务状态；
3. **合法动作分布约束**：从历史合法轨迹、技能库或 VAE/动作 chunk 中采样；
4. **非法动作不进入世界模型打分**，直接由规则门拒绝；
5. **规划器候选与训练分布对齐**：对工具调用也可学习“技能序列”或“工具调用块”，而不是逐 token 自由生成。

来源：`https://arxiv.org/pdf/2611.26825.pdf`

---

## 5. SIGReg 不是万能防坍塌方案

《LeJEPA Features Are Not Isotropic, and Should Not Be》对 SIGReg 提出两点质疑：

1. **正则化器可能过弱。**  
   在高维空间中，SIGReg 依赖随机一维投影和 Epps–Pulley 统计量；论文称秩降至 64 维中的 48 维甚至 32 维时，仍可能被判定为接近各向同性高斯。增加投影数不能完全解决这个问题。

2. **各向同性高斯目标与表示对齐存在冲突。**  
   对齐项会让模糊/视图差异大的样本具有更小的 embedding 范数，使幅度与方向产生依赖；而各向同性高斯要求幅度和方向独立。论文提出 PolarReg，分别约束幅度分布、方向分布以及必要的角度结构，在 ImageNet-1k 上报告更快收敛和略高准确率。

### 5.1 工程上的正确做法

不要把“embedding 方差大”“有效秩高”或“SIGReg loss 低”单独当成成功。应同时监控：

- 有效秩 / participation ratio；
- 协方差特征值分布；
- 样本间 cosine 分布；
- 邻居一致性和动作条件分离度；
- 下游 hit@k、ndcg、工具成功率和任务完成率；
- 不同随机种子下的稳定性。

SIGReg、VICReg、EMA、stop-gradient、BYOL、动作条件和多步损失不是互斥选项，但必须做消融，不能把某一种技巧写成必然有效的根因。

来源：`https://arxiv.org/pdf/2611.31216v1`

---

## 6. 测试时适应：部署后继续更新预测器

JEPA-TTT 面向动力学变化场景：预训练动作条件 JEPA 世界模型后，在部署时冻结视觉编码器和奖励头，只更新预测器；使用 dense replay 保存每个时间偏移的预测窗口，并在每个 replanning step 做最多一次更新。

论文报告在 4 个连续控制环境的 8 种动力学偏移上，500 个测试 episode 后自回归潜在预测 MSE 平均下降 83%，规划分数平均提升 153%。

### 6.1 对软件 Agent 的对应设计

Agent 上线后也会遇到“动力学变化”：

- 工具返回格式变化；
- API 版本升级；
- 页面结构改版；
- 权限和业务规则变化；
- 模型生成的工具参数分布漂移。

可以让世界模型/转移预测器在影子模式下持续学习：

1. 只更新预测器或轻量适配层，不直接更新策略；
2. 用真实工具结果作为自监督目标；
3. 保留回放缓冲区和版本号；
4. 新预测器先做离线回归，再影子打分；
5. 若预测误差、OOD 分数或工具失败率超阈值，回滚到规则状态机或人工接管。

注意：测试时适应不能绕过安全门。模型可以更新预测，但不能自行获得删除、支付、发布、授权等高危动作权限。

来源：`https://jepa-ttt.github.io/`

---

## 7. 面向 LLM Agent 评测的转移模型协议

### 7.1 一条轨迹应记录的字段

| 字段 | 用途 |
|---|---|
| `state_before` | DOM/UI、API 响应、数据库版本、消息上下文、权限态 |
| `action` | 工具名、参数、动作类型、目标对象、关系类型 |
| `action_valid` | Schema、权限、前置条件是否通过 |
| `tool_result` | 成功/失败、错误码、返回资源、延迟、成本 |
| `state_after` | 真实下一状态，用于监督预测器 |
| `expected_effects` | 预期字段变化，如订单 ID 存在、状态变为 submitted |
| `failure_class` | 参数错误、权限缺失、超时、版本冲突、业务拒绝、模型误判 |
| `recovery_action` | 重试、改参、回滚、澄清、人工接管 |
| `group_id` | 用户、会话、任务、环境、工具版本 |
| `timestamp` | 时间切分和泄漏检查 |
| `task_success` | 最终端到端结果，而不是单步预测结果 |

### 7.2 必须比较的模型阶梯

1. **规则状态机**：适合确定性业务流程，是最强基线之一。
2. **Identity / persistence**：假设状态不变或直接沿用当前状态。
3. **Global mean**：预测训练集平均下一状态。
4. **Source-conditional mean / kNN mean**：按当前状态检索相似历史转移。
5. **Action-conditioned linear model**：状态 + 工具/动作/关系特征。
6. **Sequence model**：加入历史窗口、工具结果和错误恢复序列。
7. **JEPA-style latent predictor**：编码器、预测器、EMA/SIGReg 或其他防坍塌正则。
8. **LLM-only / LLM + RAG / LLM + 工具执行**：端到端业务基线。
9. **完整混合系统**：LLM 任务编译 + 状态预测 + 规划/检索 + 安全门 + 事后校验。

### 7.3 评测门禁

一个 Agent 转移预测器只有同时满足以下条件，才值得进入影子模式：

- 在分组留出和时间留出上超过 global/source-conditional 基线，置信区间不包含 0；
- 动作/工具条件消融显著优于无条件模型；
- hit@k、ndcg@k、工具结果字段准确率和失败类型分类同步改善；
- 多步 rollout 误差不随 horizon 快速爆炸；
- 对未见工具、未见参数、未见页面版本有 OOD 检测，而不是强行输出高置信预测；
- 预测风险与真实工具失败、任务失败和安全违规相关；
- 端到端任务成功率、动作数、恢复率、成本和时延不劣于现有规则/LLM 基线。

### 7.4 不能作为通过证据的指标

- 单步 cosine 高；
- 训练集 loss 低；
- embedding 方差大或有效秩高；
- 随机 pair split 上的 hit@5；
- 只在同一用户、同一会话、同一工具版本内测试；
- 用最终状态中的字段预测同一状态；
- 候选库只包含正样本或高度相似样本；
- 模型预测成功但真实工具调用失败，却没有事后校验。

---

## 8. 可落地的最小代码结构

建议在 `agi-eval-bench` 或独立 `agent-transition-bench` 中新增：

```text
agent-transition-bench/
  README.md
  schema/
    transition.schema.json
  data/
    sample_trajectories.jsonl
  baselines/
    constant.py
    knn_transition.py
    action_conditioned_ridge.py
  metrics/
    retrieval.py
    bootstrap.py
    leakage.py
  gates/
    transition_gate.py
  tests/
    test_metrics.py
    test_group_split.py
    test_no_future_leakage.py
```

最小 JSONL 示例：

```json
{
  "group_id": "session-001",
  "timestamp": "2026-12-27T10:00:00+08:00",
  "state_before": {"page": "order_create", "draft_version": 3},
  "action": {
    "tool": "create_order",
    "params": {"cart_id": "cart_123", "coupon": null}
  },
  "tool_result": {"ok": true, "order_id_present": true, "error_code": null},
  "state_after": {"page": "order_detail", "order_status": "submitted", "version": 4},
  "expected_effects": ["order_id_present", "page=order_detail"],
  "failure_class": null,
  "task_success": true
}
```

注意：`state_after` 和 `tool_result` 只能作为训练/评估标签，不能出现在预测器输入中；`expected_effects` 可以由动作和业务规则生成，但不能直接复制真实结果。

---

## 9. 来源清单

1. Rodrigo-Ginés, *Agentic-JEPA: A Self-Supervised World Model for Planning in Text-Based Agent Environments*, 2026 preprint.  
   https://www.franrodrigo.es/papers/agentic-jepa-a-self-supervised-world-model-for-planning-in-text-based-agent.pdf
2. Maes et al., *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*, 2026 preprint.  
   https://arxiv.org/pdf/2603.19312v1
3. Couso Coddou et al., *Skill-JEPA: Learning Planner-Aligned Action Spaces for World Models*, 2026 preprint.  
   https://arxiv.org/pdf/2611.26825.pdf
4. Das & Chaudhari, *LeJEPA Features Are Not Isotropic, and Should Not Be*, 2026 preprint.  
   https://arxiv.org/pdf/2611.31216v1
5. Zhang et al., *JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts*, NeurIPS 2026 Workshop.  
   https://jepa-ttt.github.io/
6. Ren et al., *Planning from Imitation: Slow Features and On-Policy Data for JEPA World Models*, 2026 preprint.  
   https://arxiv.org/abs/2612.22322
7. Assran et al., *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*, 2025.  
   https://arxiv.org/html/2506.09985
8. Balestriero & LeCun, *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, 2025.  
   https://arxiv.org/abs/2511.08544v2

---

## 10. 未验证与边界

- 本轮合成实验是 NumPy 线性模型实验，不包含神经网络训练、EMA、SIGReg 或真实 LLM embedding。
- Agentic-JEPA、LeWorldModel、Skill-JEPA、JEPA-TTT 等均为新预印本或 Workshop 论文，本次未完整复现其代码和训练结果。
- 论文中的成功率、训练成本和规划时延来自各自实验设置，不能直接外推到软件 Agent、企业工作流或本地 CPU 环境。
- 对真实 Agent 数据，必须先做脱敏、权限边界、时间切分和工具版本核对；不能把用户隐私、token、密钥或内部业务数据上传到未授权服务。
