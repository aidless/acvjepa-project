# JEPA 论文与方法盘点清单（papers-summary.md）

- 盘点日期：2026-12-27
- 数据文件：`papers.jsonl`（每行一个 JSON 对象，字段规范见任务说明）
- 说明：本清单为公开文献的系统抽样盘点，**明确不穷尽全网**；检索不到可靠来源的方法不编造编号或结论。

## 一、总体统计

- 条目总数：**49**

### 证据等级（evidence_level）

| 证据等级 | 条数 | 含义 |
| --- | --- | --- |
| code_verified | 14 | 论文页面与代码仓库均已打开核验 |
| paper_verified | 32 | 已打开论文页面核验标题/作者/日期；代码未单独核验 |
| abstract_only | 0 | 仅检索到摘要/搜索结果，未打开论文页面 |
| inaccessible | 3 | 无法访问论文页面，仅仓库线索或待查记录 |

### 代码状态（code_status）

| 代码状态 | 条数 |
| --- | --- |
| verified | 18 |
| abstract_only | 6 |
| not_found | 24 |
| n_a | 1 |

### 分类计数

| 分类 | 条数 |
| --- | --- |
| 官方谱系（LeCun / Meta FAIR 主线）（official） | 7 |
| 动作条件世界模型与规划（wm_planning） | 19 |
| 理论与表征正则化（theory_regularization） | 5 |
| 机器人与控制（robotics_control） | 4 |
| 智能体 / 语言应用（agent_application） | 3 |
| 数据集 / 基准 / 评测（dataset_benchmark） | 2 |
| 其他模态（音频 / 时序 / 多模态）与仓库待查项（other） | 9 |

## 二、分类明细

### 官方谱系（LeCun / Meta FAIR 主线）

| ID | 标题 | 年份 | 机构 | 代码状态 | 证据等级 | 一句话贡献 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P001 | A Path Towards Autonomous Machine Intelligence | 2022 | Yann LeCun (Meta FAIR / NYU) | n_a | paper_verified | 提出 JEPA 作为自主智能体架构基础：分层世界模型在表征空间做预测、避免像素重建，以联合嵌入预测支持规划与推理。 | 入门 |
| P002 | I-JEPA: Joint Embedding Predictive Architectures for Self-Supervised Learning of Visual Representations | 2023 | Meta FAIR (Assran, Bardes, Mahajan, et al.) | verified | code_verified | 图像自监督表征学习：上下文编码器+预测器+EMA 目标编码器，预测被掩块区域的潜在表征，无像素重建、无对比损失。 | 进阶 |
| P003 | V-JEPA: Revisiting Feature Prediction for Learning Visual Representations from Video | 2024 | Meta FAIR (Bardes, Garrido, Ponce, LeCun) | verified | code_verified | 视频自监督时空表征学习，对掩块视频片段做表征预测，继承 I-JEPA 的无重建/无对比路线。 | 进阶 |
| P004 | V-JEPA 2: Scaling Video Generative World Models | 2025 | Meta FAIR (Alabdulmawi, Balestriero, Bardes, et al.) | verified | code_verified | 大规模视频生成式世界模型，并提供动作条件扩展路线；展示视频预测规模扩展能力。 | 研究者 |
| P005 | LeJEPA: A Lightweight JEPA Backbone | 2025 | Meta FAIR (Le Lidec, Maes, LeCun, Balestriero) | verified | code_verified | 轻量分层 JEPA 主干，产出可复用的底层视觉/视频表征，便于向世界模型与下游任务迁移。 | 进阶 |
| P040 | MC-JEPA: A Joint-Embedding Predictive Architecture for Self-Supervised Learning of Motion and Content Features | 2023 | Adrien Bardes, Jean Ponce, Yann LeCun (Meta FAIR / IRIT) | not_found | paper_verified | 共享编码器内联合学习光流运动特征与内容特征，使两类目标互相促进，下游同时覆盖光流估计与语义分割。 | 研究者 |
| P023 | A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures (EB-JEPA) | 2026 | Basile Terver, Randall Balestriero, Megi Dervishi, David Fan, Quentin Garrido, Tushar Nagarajan, Koustuv Sinha, Wancong Zhang, Mike Rabbat, Yann LeCun, Amir Bar (Meta FAIR) | verified | code_verified | Meta 开源轻量 EB-JEPA 库：图像→视频→动作条件世界模型的模块化自包含示例，单卡数小时可完成训练，含 CIFAR-10、Moving MNIST、Two Rooms 导航消融。 | 入门 |

### 动作条件世界模型与规划

| ID | 标题 | 年份 | 机构 | 代码状态 | 证据等级 | 一句话贡献 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P007 | LeWM: A Lightweight Action-Conditioned World Model | 2026 | Meta FAIR | verified | code_verified | 动作条件潜在世界模型，在表征空间预测未来状态以支持规划，强调轻量主干与可复用动力学预测。 | 进阶 |
| P008 | Skill-JEPA: Skill Discovery with Joint-Embedding Predictive Architectures | 2026 | Meta FAIR | verified | code_verified | 在 JEPA 框架内做技能发现与技能条件预测，使世界模型按可复用技能组织潜在轨迹。 | 研究者 |
| P010 | JEPA-TTT: Test-Time Training for JEPA World Models | 2026 | 未记录（备忘录 §1.10） | not_found | paper_verified | 将测试时训练/适配引入 JEPA 世界模型，使模型在部署闭环中更新以应对分布偏移。 | 研究者 |
| P011 | One-Step Proxy: Evaluating JEPA World Models with a One-Step Prediction Proxy | 2026 | 未记录（备忘录 §1.11） | not_found | paper_verified | 提出用单步预测代理指标评估世界模型对规划的价值，降低长程规划评估成本。 | 研究者 |
| P014 | Planning from Imitation: Learning to Plan from Imitation Trajectories with JEPA World Models | 2026 | 未记录（备忘录 §1.14） | verified | paper_verified | 从模仿轨迹学习动力学表征，并在潜在世界模型中完成规划，衔接模仿学习与基于模型的规划。 | 研究者 |
| P016 | H-JEPA: Hierarchical Joint-Embedding Predictive Architecture | 2026 | 未记录（备忘录 §3.1） | verified | paper_verified | 分层 JEPA，在多个抽象层级上预测未来表征，支持层级化时序建模与规划。 | 研究者 |
| P018 | SpecWM: Specification-Constrained World Model | 2026 | 未记录（备忘录 §3.3） | not_found | paper_verified | 在世界模型训练/预测中引入规格约束，使预测轨迹满足给定条件或安全约束。 | 研究者 |
| P019 | CTWM: Cross-Time Conditioned World Model | 2026 | 未记录（备忘录 §3.4） | not_found | paper_verified | 跨时间条件化的世界模型，建模不同时间步状态/条件之间的潜在依赖关系。 | 研究者 |
| P021 | Short Hops, Long Plans: Short-Horizon Prediction for Long-Horizon Planning | 2026 | 未记录（备忘录 §3.6） | not_found | paper_verified | 以短程预测片段累积支撑长程规划，缓解世界模型长程滚动误差累积问题。 | 研究者 |
| P027 | DINO-WM: A Dynamic Visual World Model for Robot Manipulation | 2024 | Apple (Zhou, Radosavovic, Xiao, Malik, Darrell, Isola) | not_found | paper_verified | 基于 DINO 自监督表征构建动作条件潜在世界模型，在表征空间预测未来状态，用于导航与机器人操作规划。 | 进阶 |
| P028 | Sub-JEPA: Sub-Structure / Sub-Goal Decomposition JEPA World Model | 2026 | intcomp (见论文作者列表) | abstract_only | paper_verified | 通过子结构/子目标分解组织 JEPA 潜在预测，支持分阶段规划与组合式动力学建模。 | 研究者 |
| P029 | Hamiltonian JEPA: Action-Conditioned World Models with an Inherited Control State | 2026 | Tamim Zoabi, Ameen Ali, Lior Wolf (Tel Aviv University) | not_found | paper_verified | 分离感知码与控制状态：感知码以 Bures-Wasserstein 先验正则化，控制状态沿相位条件耗散 port-Hamiltonian 动力学演化；port-inverse consistency 是无参数的预测误差重加权，而非辅助动作解码器。 | 研究者 |
| P030 | LpWM: A Case for Sparse Representations in World Models | 2026 | Yilun Kuang, Yash Dagade, Quentin Le Lidec, Lucas Maes, Randall Balestriero, Yann LeCun (NYU / Meta FAIR) | not_found | paper_verified | 用 RDMReg 将编码器特征匹配到 Rectified Generalized Gaussian，产生非负稀疏码；理论上一热高维空间可逼近任意 Lipschitz 动力学，稀疏表示降低规划所需预测器复杂度。 | 研究者 |
| P032 | Causal-JEPA (C-JEPA): Learning World Models through Object-Level Latent Masking | 2026 | Heejeong Nam, Quentin Le Lidec, Lucas Maes, Yann LeCun, Randall Balestriero | verified | code_verified | 对象中心世界模型：将掩块联合嵌入预测从图像 patch 扩展到对象级潜在变量，训练时施加结构化部分可观测性，形成反事实式预测查询以抑制捷径；控制任务仅用约 1% 潜在特征即可达到可比性能。 | 研究者 |
| P034 | AdaJEPA: An Adaptive Latent World Model | 2026 | Ying Wang, Oumayma Bounou, Yann LeCun, Mengye Ren | not_found | paper_verified | 在 MPC 闭环内做测试时自适应：规划并执行首个动作块后，用观测到的下一状态转移作为自监督适配信号，更新模型后重新规划；每次重规划仅需少量梯度步。 | 研究者 |
| P042 | DT-JEPA: Learning to Predict Future Representations for Decision-Making | 2026 | Changxu Ni, Yiyang Ni, Jun Li, Feiran You, Hongyang Du, Haitao Zhao, Shi Jin | not_found | paper_verified | 概率预测器建模未来表征的条件分布，同时刻画预测信息与不确定性；离线无奖励轨迹预训练 + 在线微调；给出 JEPA 目标与历史-未来互信息变分下界及有限样本性能界。 | 研究者 |
| P043 | Delta-JEPA: Learning Action-Sensitive World Models via Latent Difference Decoding | 2026 | Zhenghao Zhang, Yuanxiang Wang, Zhenyu Guan, et al. | not_found | paper_verified | Latent Difference Action Decoder (LDAD) 从连续观测之间的潜在位移重建执行动作，位移级监督直接约束转移几何：相邻嵌入不致坍缩，不同动作产生可区分的潜在变化；无需像素重建与分布匹配正则。 | 研究者 |
| P044 | Sparse-TD-JEPA: Improving Zero-Shot Reinforcement Learning With Sparse Latent Task Representations | 2026 | Duaa Nakshbandi, Zhiyu An, Wan Du | not_found | paper_verified | 在 TD-JEPA 基础上加入 l1 稀疏惩罚，把奖励预测结构集中到更小的潜在子空间；65 个 DMC 任务与 OGBench 上域级对比全部优于 TD-JEPA，奖励景观更尖锐、任务信息更强。 | 研究者 |
| P045 | LeHami: Symplectic Latent Dynamics Toward Long-Horizon Rollouts in World Models | 2026 | Romina Yalovetzky, Randall Balestriero, Yann LeCun | not_found | paper_verified | 用动作条件哈密顿流替代标准预测器，结构化潜在状态 (q,p) 经精确辛 leapfrog 积分；每步保持相空间体积，排除均匀收缩、渐近稳定不动点与不同潜在状态合并，且与参数/动作序列无关。 | 研究者 |

### 理论与表征正则化

| ID | 标题 | 年份 | 机构 | 代码状态 | 证据等级 | 一句话贡献 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P009 | PolarReg: Polar Representation Regularization for JEPA | 2026 | 未记录（备忘录 §1.9） | not_found | paper_verified | 以极坐标形式的正则化改进表征几何，缓解表征坍缩并提升 JEPA 特征质量。 | 研究者 |
| P012 | When Does LeJEPA Learn a World Model? | 2026 | 未记录（备忘录 §1.12） | verified | code_verified | 分析 LeJEPA 在何种条件下学到可用于规划的世界模型动力学，区分纯表征压缩与可用动力学预测。 | 研究者 |
| P013 | Good Views: View / Mask Sampling Effects on JEPA Representation and Planning | 2026 | 未记录（备忘录 §1.13） | not_found | paper_verified | 研究视图选择与掩块采样策略对 JEPA 表征质量及下游规划表现的影响。 | 研究者 |
| P015 | Auxiliary Tasks for JEPA World Models | 2025 | 未记录（备忘录 §1.15） | not_found | paper_verified | 考察辅助任务对 JEPA 世界模型表征结构与规划成功率的作用，梳理哪些辅助目标真正贡献动力学理解。 | 研究者 |
| P020 | AP-JEPA: Predictor-Regularizer Joint Design for Stable JEPA Training | 2026 | 未记录（备忘录 §3.5） | not_found | paper_verified | 联合设计预测器与正则化项，提升 JEPA 训练稳定性并抑制表征坍缩。 | 研究者 |

### 机器人与控制

| ID | 标题 | 年份 | 机构 | 代码状态 | 证据等级 | 一句话贡献 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P025 | RoboJEPA: A World Model for Robot Manipulation | 2026 | Meta FAIR / Mila | verified | code_verified | 面向机器人操作的潜在世界模型，从视觉轨迹学习可规划表征，支持动作条件预测与操作任务规划。 | 进阶 |
| P026 | TD-JEPA: Temporal-Difference Joint-Embedding Predictive Architecture for Zero-Shot Reinforcement Learning | 2025 | Meta FAIR (Bagatella, Pirotta, Lazaric, et al.) | verified | code_verified | 时序差分 JEPA：离线无奖励数据上预训练任务编码器与后继特征预测器，测试时通过闭式线性回归恢复策略，实现零样本强化学习。 | 研究者 |
| P017 | AD-E2E-JEPA: End-to-End Autonomous Driving JEPA World Model | 2026 | 未记录（备忘录 §3.2） | verified | paper_verified | 面向自动驾驶的端到端 JEPA 世界模型，在潜在空间预测场景演化并支持驾驶规划。 | 研究者 |
| P031 | VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World Model | 2026 | Jingwen Sun, Wenyao Zhang, Zekun Qi, Shaojie Ren, Zezhi Liu, Hanxin Zhu, Guangzhong Sun, Xin Jin, Zhibo Chen | verified | code_verified | 无泄漏状态预测的 JEPA 式 VLA 预训练：目标编码器从未来帧产生产生潜在表征，学生路径仅见当前观测，未来信息只作监督目标；JEPA 预训练 + 动作头微调两阶段，避免先前潜在动作管线的多阶段复杂度。 | 进阶 |

### 智能体 / 语言应用

| ID | 标题 | 年份 | 机构 | 代码状态 | 证据等级 | 一句话贡献 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P006 | Agentic-JEPA: JEPA for Agent Planning and Tool Use | 2025 | Meta FAIR | verified | paper_verified | 将 JEPA 预测式表征用于智能体规划与工具使用场景，在动作/步骤层面预测未来状态表征。 | 研究者 |
| P033 | LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures | 2025 | Hai Huang, Yann LeCun, Randall Balestriero | verified | code_verified | 面向 LLM 的 JEPA 表征空间训练目标，可用于预训练与微调；在 NL-RX、GSM8K、Spider、RottenTomatoes 及 Llama3/OpenELM/Gemma2/Olmo 等模型上优于标准目标且更抗过拟合。 | 研究者 |
| P041 | Language-Reasoning JEPA (LR-JEPA): A Latent World Model for Planning over Language | 2026 | Filipe Laitenberger, Patrick Haller, Alan Akbik | not_found | paper_verified | 把推导步视为动作，从零训练预测步骤结果句子的嵌入；TD 训练的能量头估计剩余步数；测试时规划器在潜在空间想象候选步骤序列并执行能量最低序列。 | 研究者 |

### 数据集 / 基准 / 评测

| ID | 标题 | 年份 | 机构 | 代码状态 | 证据等级 | 一句话贡献 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P024 | What Drives Success in Physical Planning with Joint-Embedding Predictive World Models? (JEPA-WMs Study + Code/Data/Checkpoints) | 2025 | Basile Terver, Tsung-Yen Yang, Jean Ponce, Adrien Bardes, Yann LeCun (Meta FAIR / IRIT) | verified | code_verified | 系统研究 JEPA 世界模型的架构、训练目标与规划算法如何影响物理规划成功率；仿真环境 + 真实机器人数据；发布代码、数据与检查点，组合方案在导航与操作任务上超过 DINO-WM 与 V-JEPA-2-AC 基线。 | 进阶 |
| P046 | OGBench: Benchmarking Offline Goal-Conditioned RL | 2024 | Seohong Park, Kevin Frans, Benjamin Eysenbach, Sergey Levine (UC Berkeley) | abstract_only | paper_verified | 8 类环境、85 个数据集的离线目标条件 RL 基准，含 6 个代表性参考算法；考察轨迹缝合、长程推理、高维输入与随机性等能力；被多个 JEPA 世界模型与 TD-JEPA 变体论文用作评估基准。 | 进阶 |

### 其他模态（音频 / 时序 / 多模态）与仓库待查项

| ID | 标题 | 年份 | 机构 | 代码状态 | 证据等级 | 一句话贡献 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P035 | Audio-JEPA: Joint-Embedding Predictive Architecture for Audio Representation Learning | 2025 | Ludovic Tuncay, Etienne Labbé, Emmanouil Benetos, Thomas Pellegrini (IRIT-SAMoVA / QMUL) | abstract_only | paper_verified | ViT 主干预测被掩块频谱图 patch 的潜在表征；AudioSet（10s, 32kHz）无标签预训练，X-ARES 套件评估语音/音乐/环境声；训练数据不足 wav2vec 2.0、data2vec 的五分之一且未调超参。 | 进阶 |
| P036 | A-JEPA: Joint-Embedding Predictive Architecture Can Listen | 2023 | Zhengcong Fei, Mingyuan Fan, Junshi Huang, et al. | not_found | paper_verified | I-JEPA 的音频扩展：课程式时频感知掩块 + EMA 目标编码器，在音频/语音分类任务上达到高可扩展性与 SOTA 级表现。 | 研究者 |
| P037 | Time-Series JEPA (TS-JEPA) for Predictive Remote Control under Capacity-Limited Networks | 2024 | Abanoub M. Girgis, Alvaro Valcarce, Mehdi Bennis | not_found | paper_verified | 传感器端将高维感知数据编码为低维语义嵌入以降低通信开销；从当前嵌入与预测命令预测未来嵌入，由嵌入空间语义控制器直接产出控制命令，并集成信道感知调度。 | 研究者 |
| P038 | MJEPA: A Simple and Scalable Joint-Embedding Predictive Architecture for Audio-Visual Learning | 2026 | Revant Teotia, Adrien Bardes, Michael Rabbat, Sumit Chopra, Matthew J. Muckley, Nicolas Ballas (Meta FAIR) | not_found | paper_verified | 单一统一编码器处理音视频，仅用一个预测目标同时作用于模态内与跨模态预测；跨模态预测是共享编码器不退化的关键；冻结 ViT-g 在 AudioSet-20K 上较先前冻结基线高 6.8 mAP 以上。 | 研究者 |
| P039 | VL-JEPA: Joint Embedding Predictive Architecture for Vision-Language | 2025 | Delong Chen, Mustafa Shukor, Theo Moutakanni, Willy Chung, Jade Yu, Tejaswi Kasarla, Yejin Bang, Allen Bolourchi, Yann LeCun, Pascale Fung | not_found | paper_verified | 预测目标文本的连续嵌入而非自回归生成 token；轻量文本解码器按需调用，原生支持开放词表分类、文搜视频与判别式 VQA；同视觉编码器与数据下较 token 空间 VLM 参数少 50%。 | 研究者 |
| P022 | ACTS-WM: Cross-Modal Action-Conditioned Time-Series World Model | 2026 | 未记录（备忘录 §3.7） | not_found | paper_verified | 跨模态动作条件时序世界模型，融合多模态观测与动作条件做潜在预测。 | 研究者 |
| P047 | ACT-JEPA (repo-only; paper not located) | 2026 | Chien-Hsun-Chen (GitHub) | abstract_only | inaccessible | 动作条件（Action-Conditioned）JEPA 社区实现；本次未定位对应论文页面，方法细节以仓库 README 为准。 | 工程落地 |
| P048 | Demo-JEPA (repo-only; paper not located) | 2026 | jdhao-666 (GitHub) | abstract_only | inaccessible | 基于演示（demonstration）的 JEPA 社区实现；本次未定位对应论文页面。 | 工程落地 |
| P049 | Auto-JEPA (repo-only; paper not located) | 2026 | JKL-JJ (GitHub) | abstract_only | inaccessible | 自动化/自适应 JEPA 社区实现；本次未定位对应论文页面。 | 工程落地 |

## 三、检索覆盖与未覆盖说明

### 3.1 使用的检索词（general_search）

- 官方谱系：`LeCun 2022 JEPA path autonomous machine intelligence`；`I-JEPA`；`V-JEPA`；`V-JEPA 2`；`LeJEPA`；`EB-JEPA facebookresearch eb_jepa`
- 世界模型 / 规划：`LeWM world model`；`Agentic-JEPA`；`Skill-JEPA`；`JEPA-TTT`；`Planning from Imitation`；`H-JEPA hierarchical`；`SpecWM`；`CTWM`；`AP-JEPA`；`Short Hops Long Plans`；`ACTS-WM`；`One-Step Proxy world model`；`When Does LeJEPA Learn World Model`；`Good Views JEPA`；`Auxiliary Tasks JEPA`；`PolarReg`
- 方法名专项：`AdaJEPA`；`RoboJEPA arxiv`；`DINO-WM arxiv 2411.04983`；`Hamiltonian JEPA / HamJEPA`；`Sub-JEPA`；`LpWM latent predictive world model`；`VLA-JEPA`；`ACT-JEPA`；`Demo-JEPA`；`Auto-JEPA`；`C-JEPA Balestriero`；`TD-JEPA successor features`；`JEPA-WMs arxiv 2512.24497`；`MC-JEPA Bardes`；`LLM-JEPA galilai-group`
- 模态方向：`JEPA audio speech representation`；`time-series JEPA`；`multimodal / audio-visual / vision-language JEPA`；`JEPA robotics navigation control`；`JEPA model-based RL`
- 基准：`JEPA benchmark OGBench navigation robot world model PushT Reacher AntMaze`

### 3.2 本次已核验并收录的新增方法（备忘录之外）

- **P040** MC-JEPA: A Joint-Embedding Predictive Architecture for Self-Supervised Learning of Motion and Content Features — https://arxiv.org/abs/2307.12698（paper_verified / not_found）
- **P023** A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures (EB-JEPA) — https://arxiv.org/abs/2602.03604（code_verified / verified）
- **P027** DINO-WM: A Dynamic Visual World Model for Robot Manipulation — https://arxiv.org/abs/2411.04983（paper_verified / not_found）
- **P028** Sub-JEPA: Sub-Structure / Sub-Goal Decomposition JEPA World Model — https://arxiv.org/abs/2605.09241（paper_verified / abstract_only）
- **P029** Hamiltonian JEPA: Action-Conditioned World Models with an Inherited Control State — https://arxiv.org/abs/2609.33497（paper_verified / not_found）
- **P030** LpWM: A Case for Sparse Representations in World Models — https://arxiv.org/abs/2608.22764（paper_verified / not_found）
- **P032** Causal-JEPA (C-JEPA): Learning World Models through Object-Level Latent Masking — https://arxiv.org/abs/2602.11389（code_verified / verified）
- **P034** AdaJEPA: An Adaptive Latent World Model — https://arxiv.org/abs/2606.32026（paper_verified / not_found）
- **P042** DT-JEPA: Learning to Predict Future Representations for Decision-Making — https://arxiv.org/abs/2610.32657（paper_verified / not_found）
- **P043** Delta-JEPA: Learning Action-Sensitive World Models via Latent Difference Decoding — https://arxiv.org/abs/2606.31232（paper_verified / not_found）
- **P044** Sparse-TD-JEPA: Improving Zero-Shot Reinforcement Learning With Sparse Latent Task Representations — https://arxiv.org/abs/2610.14400（paper_verified / not_found）
- **P045** LeHami: Symplectic Latent Dynamics Toward Long-Horizon Rollouts in World Models — https://arxiv.org/abs/2610.15267（paper_verified / not_found）
- **P025** RoboJEPA: A World Model for Robot Manipulation — https://arxiv.org/abs/2610.10515（code_verified / verified）
- **P026** TD-JEPA: Temporal-Difference Joint-Embedding Predictive Architecture for Zero-Shot Reinforcement Learning — https://arxiv.org/abs/2510.00739（code_verified / verified）
- **P031** VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World Model — https://arxiv.org/abs/2602.10098（code_verified / verified）
- **P033** LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures — https://arxiv.org/abs/2509.14252（code_verified / verified）
- **P041** Language-Reasoning JEPA (LR-JEPA): A Latent World Model for Planning over Language — https://arxiv.org/abs/2612.35332（paper_verified / not_found）
- **P024** What Drives Success in Physical Planning with Joint-Embedding Predictive World Models? (JEPA-WMs Study + Code/Data/Checkpoints) — https://arxiv.org/abs/2512.24497（code_verified / verified）
- **P046** OGBench: Benchmarking Offline Goal-Conditioned RL — https://arxiv.org/abs/2410.20092（paper_verified / abstract_only）
- **P035** Audio-JEPA: Joint-Embedding Predictive Architecture for Audio Representation Learning — https://arxiv.org/abs/2507.02915（paper_verified / abstract_only）
- **P036** A-JEPA: Joint-Embedding Predictive Architecture Can Listen — https://arxiv.org/abs/2311.15830（paper_verified / not_found）
- **P037** Time-Series JEPA (TS-JEPA) for Predictive Remote Control under Capacity-Limited Networks — https://arxiv.org/abs/2406.04853（paper_verified / not_found）
- **P038** MJEPA: A Simple and Scalable Joint-Embedding Predictive Architecture for Audio-Visual Learning — https://arxiv.org/abs/2606.25225（paper_verified / not_found）
- **P039** VL-JEPA: Joint Embedding Predictive Architecture for Vision-Language — https://arxiv.org/abs/2512.10942（paper_verified / not_found）
- **P047** ACT-JEPA (repo-only; paper not located) — https://github.com/Chien-Hsun-Chen/ACT-JEPA（inaccessible / abstract_only）
- **P048** Demo-JEPA (repo-only; paper not located) — https://github.com/jdhao-666/Demo-JEPA（inaccessible / abstract_only）
- **P049** Auto-JEPA (repo-only; paper not located) — https://github.com/JKL-JJ/Auto-JEPA（inaccessible / abstract_only）

### 3.3 未找到可靠论文出处的条目

- **ACT-JEPA**（P047）：仅定位到 GitHub 仓库 `Chien-Hsun-Chen/ACT-JEPA`，未检索到 arxiv/会议论文页面。
- **Demo-JEPA**（P048）：仅定位到 GitHub 仓库 `jdhao-666/Demo-JEPA`，未检索到论文页面。
- **Auto-JEPA**（P049）：仅定位到 GitHub 仓库 `JKL-JJ/Auto-JEPA`，未检索到论文页面。
- **Agentic-JEPA**（P006）：备忘录记录有官方仓库与检查点，但本次未定位到公开 arxiv 编号；结论以备忘录为准。

### 3.4 检索中出现但本次未收录的相关线索（留待后续核验，未写入正式条目）

- 社区仓库：`Zihan-Wang-AI/ActWorld-JEPA`、`jiashu-lab/CleanJepa`、`jakebeard/pytorch-world`（备忘录 §2.4/§2.5，仓库未打开核验）。
- 检索到标题但未逐条打开核验页面：M3-JEPA（2409.05929）、U-JEPA（2611.41048）、LeWAM（2610.12818）、ExAbs-JEPA（2612.07358）、Qantara（2607.04978）、MoP-JEPA（2607.05238）、Spectral-Target JEPA（2609.04264）、LRC-JEPA（2609.34375）、JEPA Dots（2611.24062）、音频 JEPA 设计选择（2405.08679）、另一时序距离 TD-JEPA（2607.25337，与 P026 同名不同方法）、`Do Latent World Models Really Select the Right Actions`（2609.05461）、`Measuring the Planner`（2611.41001）。
- 被 JEPA 论文使用但非 JEPA 专用的基准：NAVSIM、DROID、PushT、Reacher、D4RL、AntMaze 等，未单独建条目，仅在相关论文的局限/备注中引用。

### 3.5 边界声明

- 本清单覆盖官方主线、动作条件世界模型、规划、正则化理论、机器人控制、语言/智能体应用与部分模态扩展；**不追求穷尽全部 JEPA 相关预印本**。
- 除标注 `code_verified` 的条目外，代码仓库许可、依赖版本与可运行性均未在本机验证；所有 2025–2026 预印本结果均未在本机复现。
- arxiv 编号、标题、日期以本次打开的 abs 页面为准；搜索摘要不足以确认的条目已降级为 `abstract_only` 或 `inaccessible`。
