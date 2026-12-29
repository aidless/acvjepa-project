# 《从零到前沿：JEPA 完整自学指南》统一写作规格（所有章节必须遵守）

版本：2026-12-27。本文件是全书唯一大纲与风格基准。

## 1. 读者与目标
- 读者：零基础（会一点 Python 即可，不假设会深度学习/数学）。
- 目标：读完后能 (a) 用自己的话讲清 JEPA 是什么、为什么、怎么训练、为什么会坍塌；(b) 跑通最小合成实验；(c) 看懂 2025-2026 前沿论文在解决什么问题；(d) 设计并评测自己的 Agent/世界模型小项目。
- 全书是"自学教材"，不是论文堆砌。每个概念先给生活类比/直觉，再给公式（逐符号解释），再给代码或例子，最后给"所以呢"。

## 2. 证据分级（每处事实性陈述必须可归入其一，并用标签明示）
- 【已验证事实】：官方论文/官方仓库/本次实际运行结果。标注来源 URL 或"本机实验，见附录 C"。
- 【论文报告】：论文声称但本次未复现。写"论文报告/论文称"，不得写成已被独立验证。
- 【合成实验】：本机 NumPy 玩具实验结果，必须注明"不代表真实 JEPA 训练"。
- 【作者自述/二手】：博客、媒体、未复现负结果。
- 【推断】：作者基于证据的合理推测，必须写"可能/我们推测"，不得伪装成事实。
- 【未证实】：查不到可靠来源的说法，直接删除或明确写"未找到可靠来源，不要引用"。
禁止编造 arxiv 编号、URL、日期、数字、仓库许可证。所有外部事实以 `evidence-memo-20261227.md` 为准；备忘录标【未找到/疑似不存在】的条目不得写成事实。

## 3. 术语统一（首次出现给中英对照）
- JEPA = Joint Embedding Predictive Architecture，联合嵌入预测架构
- 嵌入/表示 (embedding/representation)、编码器 (encoder)、预测器 (predictor)、目标编码器 (target encoder)、指数滑动平均 EMA (Exponential Moving Average)、stop-gradient（停止梯度）
- 坍塌 (collapse)：含常数坍塌 (constant collapse) 与低秩坍塌 (low-rank collapse)
- 动作条件 (action-conditioned)、世界模型 (world model)、潜在空间 (latent space)、自回归 rollout（滚动展开）
- 线性探针 (linear probe)、有效秩 (effective rank / participation ratio)、方差比 (variance ratio)、cosine 相似度、hit@k、ndcg
- 防坍塌：VICReg、SIGReg（Sketched Isotropic Gaussian Regularization）、PolarReg、BYOL、SimSiam、EMA
- Agent 相关：状态转移 (transition)、工具调用 (tool call)、轨迹 (trajectory)、分组划分 (grouped split)、时间泄漏 (time leakage)、影子模式 (shadow mode)、零信息基线阶梯 (zero-information baseline ladder)
- 公式符号全书一致：x 输入观测；y 目标；s_x/s_y 嵌入；E/E_x/E_y 编码器；P 预测器；z 潜变量/动作条件；a 动作；D 距离；θ/φ 参数；τ EMA 系数；λ 正则权重。

## 4. 写作风格
- 中文，Markdown（GFM 表格、代码块、公式用 `$...$` / `$$...$$`）。
- 短句、列表、步骤化；每章开头有"本章你会学到"，结尾有"小结 + 自测题（3-5 题，附参考答案要点）"。
- 公式必须逐符号解释，零基础读者能读懂；复杂推导给直觉版和严格版两层。
- 代码必须可直接复制运行；标注依赖（仅 NumPy / 需 PyTorch）。
- 不吹不黑：不写"JEPA 已取代 LLM/已实现 AGI"，也不写"JEPA 已被证伪"。区分架构思想、论文结果、工程落地。
- 数字与结论必须与 evidence memo、实验 JSON、既有研究底稿一致；冲突时以核验后的 evidence memo 为准，并在章末"证据说明"记录。

## 5. 全书章节分配（两个写作 agent 各写一半，文件分别落盘）

### 上篇 `part1-foundations.md`（第 0-9 章 + 附录 A）
- 第 0 章 导读：这本书怎么用、证据分级、一张全景图
- 第 1 章 三个生活类比：猜拼图、看球赛、学开车（直觉建立）
- 第 2 章 零基础预备课：向量/相似度/损失/梯度下降/过拟合，用最小例子讲
- 第 3 章 JEPA 是什么：原始形式、公式逐符号、能量视角、为什么在表示空间预测
- 第 4 章 它和谁不一样：对比学习/重建式生成模型/自监督/LLM/世界模型（大对照表 + 本质区别 + "不是谁取代谁"）
- 第 5 章 架构演进故事线：I-JEPA→V-JEPA→V-JEPA 2/2-AC→LeJEPA，每章讲"解决了什么新问题、代价是什么"
- 第 6 章 动手：最小 NumPy JEPA（引用并讲解 `zero-to-hero/minimal_jepa_numpy.py` 与真实结果表 `jepa_toy_results.md`，逐行讲核心 30 行）
- 第 7 章 PyTorch 教学版对照（引用 `minimal_jepa_pytorch.py`，讲清与 NumPy 版对应关系、真实训练一个视觉 JEPA 的资源门槛）
- 第 8 章 坍塌与防坍塌：为什么会塌、EMA/stop-grad/VICReg/SIGReg/PolarReg 各自解决什么、消融矩阵怎么设计
- 第 9 章 动作条件与规划：可识别性直觉、合成动作实验、Agentic-JEPA、LeWorldModel、Skill-JEPA、规划器动作空间错配、多步 rollout 误差累积

### 下篇 `part2-frontier-practice.md`（第 10-19 章 + 附录 B/C）
- 第 10 章 评测方法论：零信息基线阶梯、指标分层（表示/检索/多跳/动作/任务/可靠性）、分组与时间划分、bootstrap CI、泄漏检查
- 第 11 章 负结果精读："常数赢了"记忆预测实验（设置、数字、为什么不能证伪 JEPA、5 倍提升撤回的教训）
- 第 12 章 软件 Agent 的 JEPA 化改造：结构化状态、转移 schema、动作 DSL/JSON Schema 校验、风险预测、影子模式、评测门禁
- 第 13 章 LLM×JEPA 混合 Agent：三层分工、消息契约、双时标控制、安全验证器、降级与人工接管
- 第 14 章 2025-2026 前沿地图：按"表示学习/世界模型/动作与规划/测试时适应/Agent 应用"五块，每块 2-5 项，每项：解决什么、证据等级、局限、链接
- 第 15 章 开源生态与复现指南：仓库表（地址/许可证/权重/命令/成熟度），以 evidence memo 核验结果为准
- 第 16 章 学习路线图：4 阶段（补数学→跑玩具→复现论文→做项目），每阶段周计划、资源、验收标准
- 第 17 章 项目实战清单 P0-P4：从基线审计到闭环 A/B，每个项目给数据格式、代码入口、通过条件、常见失败
- 第 18 章 常见误区 20 条（每条：误区→为什么错→正确做法）
- 第 19 章 数据与算力现实：被动视频 vs 动作干预数据、训练/推理成本、边缘部署、AMI Labs 等产业叙事的审慎评估
- 附录 A 符号表（若上篇已建，下篇补充）
- 附录 B 来源清单（分级、URL、访问日期 2026-12-27、核验状态）
- 附录 C 本机实验复现记录（命令、输出文件、结果摘要、局限声明）

## 6. 可复用本地材料（直接读，不要重新发明）
- `/home/user/Doubao/chats/38456305878270466/work/acvjepa-project/JEPA深度研究-记忆预测与Agent评测-20261227.md`
- `/home/user/Doubao/chats/38456305878270466/work/acvjepa-project/JEPA深度研究-二-动作条件与Agent世界模型-20261227.md`
- `/home/user/Doubao/chats/38456305878270466/work/acvjepa-project/JEPA 世界模型与主流大模型：技术架构的本质区别.md`
- `/home/user/Doubao/chats/38456305878270466/work/acvjepa-project/LLM × JEPA 世界模型混合 Agent：可实施架构蓝图.md`
- `/home/user/Doubao/chats/38456305878270466/work/acvjepa-project/正在把 JEPA 用于 AI Agent 的开源项目与研究团队.md`
- `/home/user/Doubao/chats/38456305878270466/work/acvjepa-project/JEPA 世界模型训练的最大数据与算力瓶颈.md`
- 实验脚本：同目录 `jepa_memory_baseline_audit.py`、`jepa_action_conditioning_experiment.py` 及对应 JSON。
- 新产物目录：`zero-to-hero/`（evidence-memo、minimal_jepa_*、jepa_toy_results.*）。

## 7. 交付
- 两个文件写到 `zero-to-hero/` 下：`part1-foundations.md`、`part2-frontier-practice.md`。
- 每篇 1.2 万字以上（中文计字），宁详勿略；但不要灌水重复。
- 完成后回复：文件路径、字数、引用了哪些来源、有哪些"未证实/存疑"内容被显式标注。
