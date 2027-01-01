# JEPA 深度研究：从“记忆预测输给常数”到 Agent 评测门禁

> 检索与整理时间：2026-12-27。  
> 研究对象：JEPA（Joint Embedding Predictive Architecture，联合嵌入预测架构）。  
> 结合点：AI 记忆/行为序列预测、LLM Agent 轨迹评测、可离线复现的基线审计。  
> 证据分级：**论文/官方仓库**为一级证据；**作者自述实验**为二级证据；**二手解读**仅用于导航，不单独作为事实依据。

---

## 0. 一页结论

1. **JEPA 不是一个单一模型，而是一类“在抽象表示空间预测目标表示”的架构思想。**  
   它的核心不是预测像素、token 或文本，而是让编码器先丢弃不可预测细节，再由预测器在学习到的嵌入空间中预测缺失上下文、未来状态或动作后果。

2. **“JEPA 记忆预测输给常数基线”不能推出 JEPA 已被证伪。**  
   该负结果的准确范围是：冻结 1024 维 embedding、1006 对行为共现数据、无条件 `z_t → z_{t+1}` 回归、只使用 cosine 与随机对级划分的具体设置。它证明的是：**在这个设置下，模型没有学到可迁移的状态转移信号；全局均值已经是强基线。**

3. **真正值得复用的是 JEPA 的“状态预测 + 反事实/动作条件 + 下游闭环验证”思想，而不是把视频 JEPA 硬套到软件 Agent。**  
   对浏览器、工具调用、RAG、代码 Agent，更合适的是结构化状态 JEPA：输入 DOM/API/工具结果/事件日志，预测工具调用后的状态变化、成功条件和失败恢复路径。

4. **评测必须先过“零信息基线阶梯”。**  
   任何记忆或轨迹预测模型都应同时比较：identity、全局均值、源条件均值/kNN 均值、Ridge、MLP/非线性模型、动作/关系条件模型。只看 cosine、只在标准化空间比较、只做随机窗口划分，都可能制造虚假提升。

5. **对求职和项目而言，最有差异化的落点不是训练一个大 JEPA，而是做“Agent 轨迹预测与可靠性门禁”。**  
   可把 JEPA 式潜在状态预测改造成：给定历史轨迹、动作和工具结果，预测下一步合法状态、预期工具结果、风险标签和失败类型，再用 hit@k、ndcg@k、工具成功率、多跳任务完成率和统计置信区间验收。

---

## 1. JEPA 的核心定义

### 1.1 原始形式

LeCun 在 2022 年《A Path Towards Autonomous Machine Intelligence》中把 JEPA 作为自主智能体世界模型的核心候选架构。给定输入 \(x\) 和目标 \(y\)，两个编码器分别产生：

\[
s_x=E_x(x),\qquad s_y=E_y(y)
\]

预测器根据 \(s_x\) 和可选潜变量 \(z\) 预测目标表示：

\[
\hat{s}_y=P(s_x,z)
\]

能量/损失可写成：

\[
E_w(x,y,z)=D(s_y,P(s_x,z))
\]

其中 \(D\) 可以是 L2、cosine distance 或其他表示空间距离。潜变量 \(z\) 用来表达 \(x\) 无法确定的多种未来分支，例如车辆在路口左转或右转。

来源：LeCun 2022, OpenReview PDF `BZ5a1r-kVsf`。

### 1.2 它和三类架构的区别

| 架构 | 预测对象 | 典型目标 | 主要问题 |
|---|---|---|---|
| 联合嵌入架构 JEA | 两个视图的表示应接近 | 学习不变性，如对比学习、Siamese、BYOL | 容易把不同语义压成同一向量；可能坍塌为常数 |
| 生成式架构 | 像素、token、文本或其他可观察信号 | 重建/生成原始信号 | 会消耗容量拟合不可预测细节；但输出可直接读取 |
| JEPA | 目标的抽象表示 | 在特征空间预测缺失/未来表示 | 不直接生成可读输出；表示是否包含可行动信息需另测 |

关键差别不是“用不用 Transformer”。I-JEPA、V-JEPA 都可以使用 Vision Transformer；差别在于**损失发生在哪个空间、预测什么对象、是否把动作作为条件**。

### 1.3 为什么 JEPA 要在表示空间预测

LeCun 的论证是：真实世界中大量细节不可预测，例如草叶纹理、树叶位置、随机光照。若强制模型重建每个像素，模型会把容量花在噪声上。JEPA 让目标编码器先把这些细节压缩掉，使预测器只学习与状态、语义、运动和后续行动有关的结构。

但这也带来一个风险：**编码器可能把对任务重要的信息一起丢弃。** 因此，“表示更抽象”不等于“表示更有用”；必须通过下游任务、干预实验和闭环指标证明被保留的信息确实可行动。

---

## 2. 主要架构演进

### 2.1 I-JEPA：图像块预测

I-JEPA（Assran et al., CVPR 2023）从一个可见上下文块预测同一图像中多个被遮挡目标块的表示。

关键设计：

- 上下文编码器只处理可见 patch；
- 目标编码器处理完整图像，其参数通常由上下文编码器 EMA 更新；
- 预测器接收上下文表示和目标位置 token；
- 目标块需要足够大、具有语义尺度，上下文需要空间分布足够广。

论文报告 ViT-H/14 在 ImageNet 上用 16 个 A100、约 72 小时训练，并在线性分类、目标计数、深度预测等任务上取得有竞争力的结果。

来源：`https://arxiv.org/abs/2301.08243`。

### 2.2 V-JEPA：视频特征预测

V-JEPA（Bardes et al., 2024/ICLR 2025）把同一思想扩展到视频：只通过遮挡时空区域后的特征预测学习视频表示，不使用预训练图像编码器、文本、负样本或像素重建。

论文报告最大 ViT-H/16 模型在 Kinetics-400、Something-Something-v2、ImageNet-1K 上的冻结骨干评测结果。它证明特征预测可以成为独立的视频自监督目标，但早期 V-JEPA 主要仍是感知/表示模型，不等于动作条件世界模型。

来源：`https://arxiv.org/abs/2404.08471`。

### 2.3 V-JEPA 2 与 V-JEPA 2-AC：走向动作条件世界模型

V-JEPA 2 在视频预训练表示之上，进一步用少量机器人交互数据后训练动作条件世界模型 V-JEPA 2-AC。其输入包含当前观测和动作，预测下一帧表示；规划器通过采样动作序列、在潜在空间比较目标表示来完成机器人操作。

已公开的能力包括 Franka 机械臂上的 reach、grasp、pick-and-place 等任务。但论文也明确列出限制：

- 对相机位置和动作坐标轴敏感；
- 自回归 rollout 会累积误差；
- 长时程规划的搜索空间指数增长；
- 当前目标主要是图像目标，语言目标和更长任务链仍需扩展；
- 仿真/实验室成功不能自动外推到真实生产环境。

来源：`https://arxiv.org/html/2506.09985`。

### 2.4 LeJEPA 与 SIGReg：用分布正则化对抗坍塌

LeJEPA（Balestriero & LeCun, 2025）尝试把 JEPA 训练从“EMA、stop-gradient、教师网络、调度器等经验技巧”转向更明确的分布约束。

其核心主张：

- 各向同性高斯分布是 JEPA 嵌入的理想目标分布之一；
- SIGReg（Sketched Isotropic Gaussian Regularization）通过随机投影和特征函数匹配约束嵌入分布；
- 预测损失与 SIGReg 组合后，可减少对教师-学生、stop-gradient 等启发式组件的依赖；
- 论文称核心实现约 50 行，ViT-H/14 在 ImageNet-1K 冻结线性评测中达到约 79%。

注意：这些数字和理论结论来自论文摘要/正文，本次未独立复现；“约 50 行”也不应理解为完整训练框架只有 50 行。

来源：`https://arxiv.org/abs/2511.08544v2`。

### 2.5 工程生态

| 项目 | 用途 | 成熟度判断 |
|---|---|---|
| `facebookresearch/ijepa` | I-JEPA 官方代码，已归档只读 | 适合学习图像 JEPA 拓扑 |
| `facebookresearch/jepa` | V-JEPA 官方代码 | 视频特征预测 |
| `facebookresearch/vjepa2` | V-JEPA 2 / 2-AC 代码与权重 | 最接近动作条件世界模型的官方起点 |
| `facebookresearch/eb_jepa` | 能量式 JEPA 轻量库，含图像、视频、动作条件示例 | 适合教学和小规模实验 |
| `facebookresearch/jepa-wms` | JEPA 物理世界模型、数据、权重与规划评估 | 研究工作台，许可证需单独核查 |
| `galilai-group/lejepa` / `rbalestr-lab/lejepa` | LeJEPA/SIGReg 实现 | 以官方仓库实际许可证和代码为准 |

本地 `work/acvjepa-project/正在把 JEPA 用于 AI Agent 的开源项目与研究团队.md` 已整理 VLA-JEPA、ACT-JEPA、Demo-JEPA、Auto-JEPA、JEPA-WMs、C-JEPA、EB-JEPA 等项目。该文件检索截至 2026-08-14，使用前应重新核对仓库是否仍维护、许可证、权重和最新论文版本。

---

## 3. 负结果精读：为什么“常数赢了”是有价值的实验

### 3.1 原始设置

DEV 文章《We Tried JEPA for AI Memory. A Constant Beat It.》报告：

- 1043 条行为共现边，清洗后 1006 对 `(z_t, z_{t+1})`；
- `z` 是冻结的 1024 维 chroma embedding，训练中不更新；
- 随机 80/20 划分，seed 42；
- 预测器为 Ridge（alpha=1，StandardScaler）和 MLP（256→128，ReLU，early stopping）；
- 基线包括 raw identity、全局均值、源条件均值；
- 主指标为 cosine，辅以方差比、cos>0.8 命中率和下游 hit@5/mh@5。

作者报告的关键结果：

| 方法 | cos | 方差比 | cos>0.8 命中率 |
|---|---:|---:|---:|
| raw identity | 0.6213 | — | 12.38% |
| source-conditional mean | 0.6963 | — | 10.40% |
| global mean / constant | **0.7277** | 0 | 2.97% |
| Ridge | 0.6846 | 0.554 | 12.87% |
| MLP | 0.7114 | 0.181 | 2.97% |

配对 bootstrap 95% CI：

- Ridge − global mean = -0.0431，区间 `[-0.0592, -0.0262]`；
- MLP − global mean = -0.0163，区间 `[-0.0255, -0.0085]`。

下游检索中，预测器 hit@5 为 0.069，低于 identity 的 0.143；多跳 mh@5 为 0/30。

来源：`https://dev.to/jiangguohong/we-tried-jepa-for-ai-memory-a-constant-beat-it-12oc`。  
证据等级：**作者自述、未独立复现的工程负结果**。

### 3.2 早期“5 倍提升”为什么撤回

作者最初比较了标准化输入空间中的预测器 0.690 与 identity 0.139，得到看似 5 倍提升。复查后发现：

- 0.139 来自 StandardScaler 后的输入空间；
- 同一 identity baseline 在原始向量空间是 0.6213；
- 标准化改变了向量尺度、中心化和余弦几何，跨空间比较无效。

这是 Agent 评测中非常典型的“测量装置先决定结果”的问题：**模型和基线必须在同一特征空间、同一标准化流程、同一候选库和同一划分下比较。**

### 3.3 失败机制的合理解释

文章给出的机制解释仍属于作者推断，需要消融验证：

1. **没有动作/关系条件。**  
   `z_t → z_{t+1}` 是无条件回归。若不知道发生了哪个行为、调用了哪个工具、选择了哪条路径，模型只能预测邻居分布的均值。

2. **Embedding 各向异性。**  
   冻结 chroma 向量共享较大的平均方向，任意两个原始向量本身就有约 0.62 cosine；常数均值因此容易得到 0.7277。

3. **缺少防坍塌机制。**  
   冻结目标侧 + 简单 L2 回归会把 MLP 拉向均值。MLP 方差比仅 0.181、命中率与常数相同，是坍塌迹象。

4. **数据量相对维度不足。**  
   1006 对样本面对 1024 维输入，线性模型能学到的偏离均值的信号有限。

5. **随机对级划分可能泄漏节点/会话信息。**  
   作者也承认 bootstrap 按 pair 重采样可能过于乐观；应按用户、会话、记忆节点或行为图分组划分。

### 3.4 这个负结果不能证明什么

不能说：

- JEPA 架构本身无效；
- 所有记忆预测都应放弃；
- cosine 低就代表模型没有用；
- 加入 EMA/VICReg/BYOL 一定能解决问题；
- 视频/机器人 JEPA 的成功可以直接迁移到文本记忆。

它能证明的是：**在缺少动作条件、节点级泛化、足够样本和下游闭环指标的情况下，一个冻结 embedding 上的无条件向量回归器没有超过常数基线，且不应接入检索链路。**

---

## 4. 最新研究对“一步预测损失”的补充警告

2026 年的若干预印本进一步说明，JEPA 世界模型的训练损失与规划效果并不总是一致。

- 《One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models》报告：在部分连续控制环境中，一步潜在预测误差持续下降，但规划成功率可能长期饱和甚至反向变化；作者使用冻结解码器、物理单位误差和规划 checkpoint 对比来审计这一错位。  
  来源：`https://arxiv.org/html/2610.19375`。

- 《When Does LeJEPA Learn a World Model?》讨论 LeJEPA 在何种潜变量分布和转移假设下可恢复线性可识别结构；这说明“分布正则化有效”也有前提，不能把各向同性高斯正则当成通用因果保证。  
  来源：`https://arxiv.org/html/2605.26379`。

- 《Good Views Are Not Enough: Global Counterexamples for Gaussian-Regularized JEPAs》给出高斯正则化 JEPA 的反例，提示仅约束嵌入分布仍可能保留错误的观测信息或预测风险。  
  来源：`https://arxiv.org/html/2611.12137v1`。

这些论文多为新预印本，本次只核对摘要/片段，未完整复现；但它们共同支持一个评测原则：**潜在空间一步损失只能作为过程指标，不能替代任务成功率、规划收益、工具调用正确率和安全约束违反率。**

---

## 5. 面向 Agent 记忆与轨迹评测的可执行方案

### 5.1 先做零信息基线阶梯

每条记忆/轨迹样本至少包含：

- `state_before`：当前记忆、工具结果、页面状态或环境观测；
- `action`：用户行为、工具名、参数、关系类型；
- `state_after`：下一状态或下一记忆；
- `group_id`：用户、会话、任务、节点或环境 ID；
- `timestamp`：用于时间切分，防止未来信息泄漏；
- `success`：最终任务是否成功、工具是否执行、是否被用户纠正。

必须比较：

1. **Persistence/identity**：直接用当前状态或上一条记忆。
2. **Global mean**：始终预测训练集平均目标。
3. **Source-conditional mean/kNN mean**：只根据当前状态检索训练集中最相似的若干状态并平均其后续。
4. **Ridge/线性回归**：验证是否存在可线性分离的转移信号。
5. **MLP/梯度提升/序列模型**：验证非线性和时序信号。
6. **Action/relation-conditioned model**：把动作、工具参数、关系类型和前置条件作为显式条件。
7. **JEPA-style latent predictor**：使用编码器、预测器、目标编码器或分布正则，但必须与上述基线同空间、同划分、同候选库。

### 5.2 指标不能只有 cosine

| 指标层 | 推荐指标 | 说明 |
|---|---|---|
| 表示层 | cosine、MSE、方差比、协方差/各向异性、有效秩 | 检查是否坍塌、是否被平均方向主导 |
| 检索层 | hit@1/5/10、ndcg@5、MRR、召回率 | 预测结果必须能从候选库中找到正确后续 |
| 多跳层 | mh@5、路径命中率、关系链正确率 | 防止单跳相似但多跳错误 |
| 动作层 | 工具选择准确率、参数合法率、前置条件满足率 | 对软件 Agent 比向量 cosine 更重要 |
| 任务层 | 端到端成功率、平均动作数、回退次数、人工接管率 | 最终验收指标 |
| 可靠性 | 置信区间、分组 bootstrap、校准误差、OOD 检测 | 不允许只报均值和单次 seed |

### 5.3 统计与泄漏检查

- 随机 pair split 只能作为冒烟测试；正式结果至少增加：
  - 按 `group_id` 分组留出；
  - 按时间切分；
  - 按用户/任务/环境留出；
  - 训练集与测试集之间做节点、会话、工具调用和时间窗口重叠检查。
- Bootstrap 应优先按 group 重采样，而不是把同一用户的所有 pair 当独立样本。
- 所有模型必须在同一原始空间和同一标准化空间分别报告；若使用 StandardScaler，identity 等基线也要使用相同变换。
- 对“提升”的判断应使用配对差值和 95% CI；CI 包含 0 时不能写成显著提升。
- 对多 seed 结果报告均值、标准差和最差 seed，不能只挑最好 seed。

### 5.4 软件 Agent 的 JEPA 化改造

不建议把视频 JEPA 直接用于浏览器或办公 Agent。更合适的是**结构化状态预测**：

\[
\hat{s}_{t+1}=F_\theta(s_t,a_t,o_t^{\text{tool}})
\]

其中：

- \(s_t\)：DOM/UI 树、表单状态、API 响应、数据库版本、权限态、消息上下文；
- \(a_t\)：工具名、参数、点击/输入/提交动作；
- \(o_t^{\text{tool}}\)：工具返回的结构化结果、错误码、版本号；
- \(\hat{s}_{t+1}\)：预期页面状态、资源 ID、权限变化、写入结果和下一步合法动作。

预测器可输出：

```json
{
  "expected_state": {"page": "order_detail", "status": "submitted"},
  "expected_tool_result": {"ok": true, "order_id_present": true},
  "risk": "medium",
  "failure_type": null,
  "fallback_action": "verify_order_id_before_next_step"
}
```

评测时，把“预测的预期工具结果”与真实工具结果比较；若预测成功但实际失败，应进入恢复流程，而不是继续按文本假设执行。

### 5.5 与 agi-eval-bench / eval-gate 的结合

可新增一个 `agent-transition-bench` 或 `memory-transition-audit` 模块：

1. 输入为脱敏后的 Agent 轨迹 JSONL；
2. 自动构造 `(state, action, tool_result, next_state, success)` 样本；
3. 运行零信息基线阶梯；
4. 输出 cosine、hit@k、ndcg、多跳成功率、分组 bootstrap 和泄漏检查；
5. 若模型未超过 global/source-conditional 基线，门禁直接失败；
6. 若离线指标提升但端到端任务成功率不提升，标记为“过程指标未转化为任务价值”。

这与现有评测门禁的思路一致：**不把模型自述、单次轨迹或潜在空间损失当成通过证据。**

---

## 6. 最小离线审计脚本

同目录提供 `jepa_memory_baseline_audit.py`，只依赖 NumPy，用于演示：

- 原始空间与标准化空间的 cosine；
- identity、global mean、source-kNN mean、Ridge；
- 方差比、cos>0.8 命中率、hit@5；
- 配对/分组 bootstrap 95% CI；
- 随机划分与分组划分。

它不是完整 JEPA 训练器，也不实现 EMA/SIGReg；它的作用是在训练任何复杂预测器之前，先确认数据中是否存在超过常数基线的可学信号。

### 6.1 演示运行

```bash
python3 jepa_memory_baseline_audit.py \
  --demo \
  --n 1006 \
  --dim 1024 \
  --seed 42 \
  --bootstrap 5000 \
  --output jepa_memory_audit_demo.json
```

### 6.2 真实数据格式

准备一个 NPZ 文件：

```python
import numpy as np

np.savez(
    "memory_pairs.npz",
    X=state_before_embeddings,   # shape: [N, D]
    Y=state_after_embeddings,    # shape: [N, D]
    groups=group_ids,            # shape: [N], optional
)
```

运行：

```bash
python3 jepa_memory_baseline_audit.py \
  --pairs memory_pairs.npz \
  --group-split \
  --knn-k 10 \
  --ridge-alpha 1.0 \
  --bootstrap 5000 \
  --output memory_audit.json
```

如果没有 embedding，也可以先用结构化特征：状态类型、动作类型、工具名、关系类型、时间差、成功标志等；但要注意这些特征可能已经包含标签泄漏，必须排除 `next_*`、`result_*` 等未来字段。

---

## 7. 建议的实验路线

### P0：基线审计，不训练大模型

- 复现常数基线、identity、source-conditional mean、Ridge；
- 检查原始/标准化空间差异；
- 做随机、时间、用户/节点分组划分；
- 输出 hit@5、ndcg@5、mh@5 和 CI。

**通过条件：** 复杂模型必须在同一空间和同一候选库下显著超过全局均值与源条件均值，且下游检索指标同步改善。

### P1：加入动作与关系条件

把无条件 `z_t → z_{t+1}` 改为：

\[
z_{t+1}=F(z_t,a_t,r_t,c_t)
\]

其中 `a_t` 是动作，`r_t` 是关系/工具类型，`c_t` 是时间、会话、权限等上下文。

**通过条件：** 动作条件模型在分组留出和时间留出上超过无条件模型；动作消融会显著降低结果。

### P2：加入轨迹级目标

不只预测下一向量，还预测：

- 下一步合法动作集合；
- 工具调用是否成功；
- 预期工具结果的结构化字段；
- 失败类型和恢复动作；
- 多步任务是否完成。

**通过条件：** 预测结果能被规划器或规则验证器使用，而不只是 cosine 好看。

### P3：影子模式接入 Agent

世界模型先只做旁路评分：

- 不直接控制 Agent；
- 对候选动作给出风险、预期结果和不确定性；
- 与真实执行结果比较；
- 校准风险分数和失败类型。

**通过条件：** 风险预测与真实失败相关，且误报率可接受；之后才允许影响候选动作排序。

### P4：闭环 A/B

比较：

1. LLM-only；
2. LLM + 检索记忆；
3. LLM + 规则状态机；
4. LLM + JEPA 式状态预测/风险评分；
5. 完整混合架构。

主指标为端到端任务成功率、工具调用正确率、平均动作数、恢复成功率、安全违规率和每任务成本。只有完整系统在相同任务、相同预算和相同安全阈值下改善，JEPA 模块才算产生业务价值。

---

## 8. 与现有项目文档的关系

本地 `work/acvjepa-project` 已有大量 JEPA/AC-V-JEPA 资料，本次新增内容不替代它们：

- `JEPA 世界模型与主流大模型：技术架构的本质区别.md`：适合理解 LLM 与 JEPA 的目标差异。
- `LLM × JEPA 世界模型混合 Agent：可实施架构蓝图.md`：适合设计三层 Agent、消息契约和安全门。
- `正在把 JEPA 用于 AI Agent 的开源项目与研究团队.md`：适合跟踪 V-JEPA 2-AC、JEPA-WMs、EB-JEPA 等生态。
- `JEPA 世界模型训练的最大数据与算力瓶颈.md`：适合评估训练成本和数据门槛。
- `notes/five-questions-2026-12-04.md`：记录了本地仓库离线契约、测试和工程审计边界。

本次报告的新增重点是：**用 2026-12 的记忆预测负结果、LeJEPA/SIGReg 和“一步损失不等于规划收益”的新证据，把 JEPA 从“大模型替代叙事”拉回到“可审计的状态预测模块”。**

---

## 9. 来源清单

### 一级来源：论文与官方仓库

1. Yann LeCun, *A Path Towards Autonomous Machine Intelligence*, 2022.  
   https://openreview.net/pdf?id=BZ5a1r-kVsf
2. Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*, I-JEPA, CVPR 2023.  
   https://arxiv.org/abs/2301.08243
3. Bardes et al., *Revisiting Feature Prediction for Learning Visual Representations from Video*, V-JEPA, 2024.  
   https://arxiv.org/abs/2404.08471
4. Assran et al., *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*, 2025.  
   https://arxiv.org/html/2506.09985
5. Balestriero & LeCun, *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, 2025.  
   https://arxiv.org/abs/2511.08544v2
6. Meta AI, *I-JEPA: The first AI model based on Yann LeCun’s vision for more human-like AI*, 2023.  
   https://ai.meta.com/blog/yann-lecun-ai-model-i-jepa/
7. Facebook Research, V-JEPA 2.  
   https://github.com/facebookresearch/vjepa2
8. Facebook Research, EB-JEPA.  
   https://github.com/facebookresearch/eb_jepa
9. Facebook Research, JEPA-WMs.  
   https://github.com/facebookresearch/jepa-wms

### 二级来源：负结果与近期预印本

10. jiangguohong, *We Tried JEPA for AI Memory. A Constant Beat It.*, DEV, 2026-12-26.  
    https://dev.to/jiangguohong/we-tried-jepa-for-ai-memory-a-constant-beat-it-12oc
11. *One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models*, 2026.  
    https://arxiv.org/html/2610.19375
12. *When Does LeJEPA Learn a World Model?*, 2026.  
    https://arxiv.org/html/2605.26379
13. *Good Views Are Not Enough: Global Counterexamples for Gaussian-Regularized JEPAs*, 2026.  
    https://arxiv.org/html/2611.12137v1
14. *Why and How Auxiliary Tasks Improve JEPA Representations*, 2025.  
    https://arxiv.org/html/2509.12249v1

### 本地资料

15. `work/acvjepa-project/JEPA 世界模型与主流大模型：技术架构的本质区别.md`
16. `work/acvjepa-project/LLM × JEPA 世界模型混合 Agent：可实施架构蓝图.md`
17. `work/acvjepa-project/正在把 JEPA 用于 AI Agent 的开源项目与研究团队.md`
18. `work/acvjepa-project/jepa_findings.md`

---

## 10. 未验证与禁止夸大

- 未在本机下载或训练 I-JEPA/V-JEPA/LeJEPA；报告中的论文数字来自论文摘要、正文或官方材料。
- DEV 负结果未独立复现；其数据、代码和 bootstrap 实现需拿到原始仓库后再核验。
- 2026 年新预印本可能尚未同行评审，引用时应标注“预印本”。
- 视频/机器人 JEPA 的结果不能证明文本记忆、软件 Agent 或企业工作流中存在同等收益。
- 不建议在没有动作条件、分组泛化、下游任务指标和安全门的情况下，把 JEPA 预测器直接接入生产检索或执行链路。
