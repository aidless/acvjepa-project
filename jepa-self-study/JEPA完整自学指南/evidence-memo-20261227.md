# JEPA 学习文档事实核查备忘录（evidence-memo-20261227）

- 核查日期：2026-12-27（UTC+8）
- 核查范围：任务清单内 15 篇论文、指定 GitHub 代码生态、2026 年 9–12 月补充进展与 AMI Labs 动态
- 核查方式：直接读取 arxiv.org / OpenReview 官方页面、GitHub 仓库主页 / README / LICENSE（经已授权 GitHub 连接器），辅以 general_search 定位第三方线索；未下载大文件、未训练模型
- 状态定义：
  - **已核验**：官方论文页面或官方仓库已打开，标题 / 作者 / 日期 / 编号与清单一致
  - **部分核验**：来源真实存在，但关键元数据（会议、代码、某一具体数字）未解决或存在冲突
  - **未找到**：检索后无官方页面
  - **疑似不存在**：编号解析到无关记录或无法定位
- 证据等级：
  - **一级（L1）**：arxiv / OpenReview 官方页面、官方仓库主页、官方 README / LICENSE 直接读取
  - **二级（L2）**：作者自述（项目主页、作者个人站点、仓库 README 中自报的数字与超参）
  - **三级（L3）**：第三方媒体、社区镜像、搜索摘要（仅作线索，不作为事实唯一依据）
- 通用注意事项：2026 年稿件除特别标注会议 / workshop 外均为预印本，未经同行评审；所有准确率、成功率、加速倍数均为**论文自报结果**，本备忘录未做独立复现。

---

## 一、论文逐条核验（15 条）

### 1. LeCun 2022, "A Path Towards Autonomous Machine Intelligence"（OpenReview BZ5a1r-kVsf）

- **状态**：已核验
- **URL**：https://openreview.net/forum?id=BZ5a1r-kVsf （L1）
- **日期 / 出处**：2022-06-27，OpenReview Archive Direct Upload；立场论文（position paper），无会议录用记录
- **作者 / 机构**：Yann LeCun（Meta AI / NYU，页面署名以作者主页为准）
- **标题（官方记录）**：A Path Towards Autonomous Machine Intelligence
- **一句话核心结论**：提出自主智能体架构蓝图——可配置的预测世界模型、内在动机驱动行为、分层联合嵌入架构 + 自监督学习。
- **可复现性**：概念性立场论文；无官方代码、无权重。
- **引用注意事项**：属于预印本立场文档，不要写成某会议正式论文；文中 JEPA、世界模型、MPC 规划等提法均出自此文。

### 2. I-JEPA, Assran et al., arxiv 2301.08243

- **状态**：已核验（**会议出处存在冲突，见注意事项**）
- **URL**：https://arxiv.org/abs/2301.08243 （L1）
- **日期**：v1 2023-01-19；v3 2023-04-13
- **作者 / 机构**：Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Michael Rabbat, Yann LeCun, Nicolas Ballas（Meta AI Research, FAIR）
- **标题（官方记录）**：Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture
- **会议记录（arxiv Comments 字段）**：2023 IEEE/CVF International Conference on Computer Vision（**ICCV 2023**）
- **一句话核心结论**：从单个上下文块预测同一图像各目标块的表征；掩码策略是获得语义表征的关键；ViT-Huge/14 在 ImageNet 上用 16 张 A100、72 小时内完成训练，下游线性分类 / 计数 / 深度预测表现良好。
- **可复现性**：官方仓库 https://github.com/facebookresearch/ijepa ；提供 ViT-H/14、ViT-H/16-448、IN22K ViT-H、ViT-g 权重（fbaipublicfiles）；训练入口 `main.py` / `main_distributed.py`，实验参数走 YAML 配置；许可证 CC BY-NC 4.0；仓库已归档（archived，最近 push 2024-05-08）。
- **引用注意事项**：
  - arxiv 元数据标注 **ICCV 2023**；仓库 README 文字写的是 "CVPR-23"（作者侧标签，与 arxiv 记录不一致）。在核对原始会议论文集前，**不要直接写 "CVPR 2023"**；最稳妥做法是只引 arxiv ID。
  - 权重仅限研究 / 非商业用途（CC BY-NC 4.0）。

### 3. V-JEPA, Bardes et al., arxiv 2404.08471

- **状态**：已核验
- **URL**：https://arxiv.org/abs/2404.08471 （L1）
- **日期**：2024-02-15（v1，无修订记录）
- **作者 / 机构**：Adrien Bardes, Quentin Garrido, Jean Ponce, Xinlei Chen, Michael Rabbat, Yann LeCun, Mahmoud Assran, Nicolas Ballas（Meta AI Research, FAIR）
- **标题（官方记录）**：Revisiting Feature Prediction for Learning Visual Representations from Video（模型名 V-JEPA）
- **一句话核心结论**：仅用视频特征预测目标，不依赖预训练图像编码器、文本、负样本或重建；最大 ViT-H/16 在 Kinetics-400 81.9%、Something-Something-v2 72.2%、ImageNet-1K 77.9%（冻结主干 + 轻量探针）。
- **可复现性**：官方仓库 https://github.com/facebookresearch/jepa ；提供 ViT-L/16、ViT-H/16、ViT-H/16-384 主干权重及 K400 / SSv2 / IN1K 等探针权重；训练 `app.main`、评估 `evals.main`；许可证 CC BY-NC 4.0；最近 push 2025-02-27。
- **引用注意事项**：预印本，无会议 Comments；表中分数为论文自报，冻结主干评测设定，不要改写为端到端微调结果。

### 4. V-JEPA 2, Assran et al., arxiv 2506.09985（含 V-JEPA 2-AC 动作条件版本）

- **状态**：已核验
- **URL**：https://arxiv.org/abs/2506.09985 （L1）
- **日期**：2025-06-11（v1；Comments：48 页 19 图，无会议标注）
- **作者 / 机构**：Mido Assran, Adrien Bardes, David Fan, … Yann LeCun, Michael Rabbat, Nicolas Ballas 等（Meta FAIR）
- **标题（官方记录）**：V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning
- **一句话核心结论**：先在超 100 万小时互联网视频上预训练无动作条件的 V-JEPA 2；再用不足 62 小时 Droid 无标注机器人视频后训练动作条件世界模型 **V-JEPA 2-AC**；在两个不同实验室的 Franka 机械臂上零样本完成图像目标引导的抓取放置，未采集目标环境机器人数据、无任务专项训练或奖励。
- **可复现性**：官方仓库 https://github.com/facebookresearch/vjepa2 ；代码许可证 MIT（README 注明部分第三方组件 Apache-2.0）；权重发布于 Hugging Face Hub 与 fbaipublicfiles；含 AC 检查点；README 提供训练 / 推理命令；最近 push 2026-10-29。
- **引用注意事项**：
  - V-JEPA 2-AC 是**潜空间动作条件世界模型**，不是训练出来的机器人策略（policy / VLA）；不要写成"机器人操控大模型"。
  - 机器人规划结果为论文自报、真机零样本设定；论文为预印本。
  - 仓库 README 另引用后续 V-JEPA 2.1 稿件 arxiv 2603.14482（不在本次必核清单内，引用前需单独打开核实）。

### 5. LeJEPA, Balestriero & LeCun, arxiv 2511.08544

- **状态**：已核验（仓库旧链接归属需浏览器复核，见注意事项）
- **URL**：https://arxiv.org/abs/2511.08544 （L1）
- **日期**：v1 2025-11-11；v3 2025-11-14
- **作者 / 机构**：Randall Balestriero, Yann LeCun
- **标题（官方记录）**：LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics
- **关键说法核验（对照摘要 / 仓库 README，L1+L2）**：
  - SIGReg = **Sketched Isotropic Gaussian Regularization**：属实，摘要明确命名。
  - 约 **50 行核心代码**：属实，摘要原文 "distributed training-friendly implementation requiring only ≈50 lines of code"；README 亦写 "~50 lines of core code"。
  - ImageNet **79%**：属实，但限定条件为 ImageNet-1K 预训练、冻结主干线性探针、**ViT-H/14**；摘要原文 "LeJEPA reaches 79% with a ViT-H/14"。
  - 单一折中超参、线性时间 / 显存、无 stop-gradient、无 teacher-student、无调度器：摘要逐条对应。
- **一句话核心结论**：理论上证明各向同性高斯是 JEPA 嵌入应遵循的最优分布；用 SIGReg 约束嵌入，去掉既有 JEPA 的工程启发式。
- **可复现性**：
  - 论文摘要链接 `github.com/rbalestr-lab/lejepa`；GitHub 检索未定位到 `rbalestr-lab` 账号下的独立仓库，**公开可打开的官方镜像为 https://github.com/galilai-group/lejepa**（2025-11-11 创建，1452 stars，LICENSE 文件为 CC BY-NC 4.0，最近 push 2026-01-25）；提供 `pip install lejepa` 与 MINIMAL.md 最小样例。
  - `rbalestr-lab/lejepa` 很可能为改名前的旧链接 / 重定向；正式文档引用前请在浏览器确认跳转。
- **引用注意事项**：79% 与 50 行均为论文 / 仓库自述，未经独立复现；79% 不可外推到其他骨干或评测协议；许可证 CC BY-NC 4.0，非商业使用。

### 6. Agentic-JEPA（franrodrigo.es PDF，2026 预印本）

- **状态**：部分核验
- **PDF URL**：https://franrodrigo.es/papers/agentic-jepa-a-self-supervised-world-model-for-planning-in-text-based-agent.pdf （L2，作者个人站点；镜像 `www.franrodrigo.es` 同名路径）
- **作者**：Francisco-Javier Rodrigo-Ginés（单作者；作者研究页归类 "PREPRINT · Preprint 2026 · 2 cites"，L3 辅助）
- **标题（PDF 首页）**：Agentic-JEPA: A Self-Supervised World Model for Planning in Text-Based Agent Environments
- **arxiv / 会议版本**：**未找到**。检索无对应 arxiv 编号；仓库 README 引用占位符仍为 "XXXX.XXXXX"；未定位到会议录用记录。
- **代码仓库**：https://github.com/franfj/agentic-jepa （L1；MIT 许可证；2026-03-10 创建，最近 push 2026-04-07，7 stars）；含环境代码与采集轨迹；**不提供预训练权重**（从零训练，输出 `best.pt`）。
- **数字出处核验（对照 PDF Tables 2 / 3 / 7，L2）**：
  - **100%**：原位分布（ID）环境成功率 1.000（100%），属实。
  - **0%**：分布外（OOD）环境成功率 0.000（0%），属实；与动力学类型无关。
  - ID 规划效率（efficiency）0.887，Oracle 0.990；OOD 效率 0.000。
  - **"40%" 数字**：在可读取的摘要、Table 2、Table 3、Table 7 中**未定位到对应出处**；文档不得使用该数字，除非在 PDF 正文中找到原句。
- **一句话核心结论**：用解码器 LLM 骨干分别编码状态与动作，轻量 Transformer 预测下一状态嵌入，EMA 目标编码器防坍塌；推理时无奖励信号，用预测结果与目标嵌入的余弦相似度为候选动作打分（可选 k 步前瞻）；在合成文本环境上 ID 成功、OOD 完全失败，呈现尖锐泛化边界。
- **可复现性**：代码与轨迹公开；基准为自建合成文本环境，规模很小；无权重。
- **引用注意事项**：
  - 单作者预印本、无同行评审；泛化结论仅限该套合成环境。
  - **环境数量存在内部不一致**：摘要写 17 个环境（10 训练 / 7 测试）；仓库 README 写 13 个（8 / 5）；Table 7 仅列出 12 行。正式文档应写"若干自建文本环境"，不要写死数量与划分。
  - 不要把它描述为 "LLM Agent 通用评测基准"；它是一个小样本世界模型规划实验。

### 7. LeWorldModel (LeWM), arxiv 2603.19312

- **状态**：已核验（性能数字为论文自述，见注意事项）
- **URL**：https://arxiv.org/abs/2603.19312 （L1）；HTML 版 https://arxiv.org/html/2603.19312v3
- **日期**：v1 2026-03-13；v3 2026-06-03
- **作者 / 机构**：Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, Randall Balestriero（Mila / Université de Montréal；NYU；Samsung SAIL；Brown University）
- **标题（官方记录）**：LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels
- **关键说法核验（摘要原文，L1）**：
  - **约 15M 参数**：属实，摘要 "~15M parameters"。
  - **单 GPU 数小时训练**：属实，摘要 "trainable on a single GPU in a few hours"。
  - **最高 48 倍加速**：属实，摘要 "plans up to 48x faster than foundation-model-based world models"。
  - 仅两项损失：下一嵌入预测损失 + 约束高斯嵌入的正则项；无可视化重建；潜空间 MPC 规划；惊奇度（surprise）评估可检测物理不合理事件。
- **一句话核心结论**：首个从原始像素稳定端到端训练的 JEPA 世界模型，不依赖复杂多项损失、EMA、预训练编码器或辅助监督。
- **可复现性**：官方仓库 https://github.com/lucas-maes/le-wm （MIT；4748 stars；最近 push 2026-05-26）；项目主页 https://le-wm.github.io/ ；仓库含训练 / 规划代码。
- **引用注意事项**：参数规模、训练时长、48× 加速均为摘要自报，未在本备忘录中独立复现；对照基线为"基于基础模型的世界模型"，不要泛化为所有 WM 都慢 48 倍。

### 8. Skill-JEPA, arxiv 2611.26825

- **状态**：已核验（代码仓库早期、许可证未标注，见注意事项）
- **URL**：https://arxiv.org/abs/2611.26825 （L1）
- **日期**：2026-11-19（v1）；cs.RO / cs.LG
- **作者 / 机构**：Tomás Couso Coddou, Christ Devia, Rex G. Liu, Rodrigo Toro Icarte
- **标题（官方记录）**：Skill-JEPA: Learning Planner-Aligned Action Spaces for World Models
- **数字核验（摘要原文，L1）**：
  - 距离目标 80 步的目标上，平均成功率 **42% → 62%**：属实（跨三个 JEPA 世界模型、四个基准、四个规划器）。
  - AntMaze 中距目标两个迷宫单元的成功率 **0.4% → 38%**：属实。
- **一句话核心结论**：用以当前状态为条件的 VAE 把短动作序列编码为潜技能（标准高斯先验）；世界模型预测技能效果，规划器在同一高斯上搜索技能；只增加一个模块、与世界模型端到端训练，规划器本身不改动，无子目标 / 层级 / 手工技能。
- **可复现性**：代码 https://github.com/tcouso/Skill-JEPA （2026-11-17 创建，最近 push 2026-11-19，0 stars；**仓库未检测到 LICENSE 文件**）；基准涵盖 PushT、AntMaze 等仿真环境。
- **引用注意事项**：预印本；代码刚发布、成熟度低；许可证缺失，商用前必须先核实授权；成功率为论文自报。

### 9. "LeJEPA Features Are Not Isotropic, and Should Not Be" / PolarReg, arxiv 2611.31216

- **状态**：已核验（编号、标题、作者均匹配；摘要未附代码链接）
- **URL**：https://arxiv.org/abs/2611.31216 （L1）
- **日期**：2026-11-23（v1）；cs.CV / cs.LG
- **作者**：Richeek Das, Pratik Chaudhari
- **标题（官方记录）**：LeJEPA Features Are Not Isotropic, and Should Not Be；提出的正则项名为 **PolarReg**。
- **一句话核心结论**：论证 SIGReg 在实践中无法达成各向同性高斯；对齐项与 SIGReg 冲突（把特征幅值与方向耦合）；PolarReg 只约束幅值与方向的边缘分布、不强求二者独立；ImageNet-1K 上以 4.7× 更少轮次达到 LeJEPA 及其变体精度，最终准确率高 1.8 个点；ImageNet-100 上改进正则项以 1.3× 更少轮次达到 SIGReg 最终精度。
- **可复现性**：摘要页面未附代码链接；本备忘录未检索到配套官方仓库。
- **引用注意事项**：该文是对 LeJEPA / SIGReg 的**理论批评**，引用时不要写成 LeJEPA 官方改进；所有轮次与精度提升为论文自报；预印本。

### 10. JEPA-TTT, jepa-ttt.github.io（arxiv 2610.00722）

- **状态**：已核验
- **URL**：论文 https://arxiv.org/abs/2610.00722 （L1）；项目主页 https://jepa-ttt.github.io/ （L2）；PDF https://jepa-ttt.github.io/static/pdfs/jepa-ttt.pdf
- **日期**：v1 2026-09-30；v2 2026-12-15
- **作者 / 机构**：Zheyuan Zhang, Suyu Ye, Nakul Agarwal, Hossein Nourkhiz Mahjoub, Ehsan Moradi Pari, Daniel Khashabi, Tianmin Shu, Vaishnav Tadiparthi（Honda Research Institute USA；Johns Hopkins University）
- **标题（官方记录）**：JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts
- **会议标注（arxiv Comments，L1）**：Accepted to **World Models in Physical AI Workshop @ NeurIPS 2026**；属 workshop 论文，非 NeurIPS 主会。
- **数字核验（摘要原文，L1）**：500 个测试回合后，自回归潜预测误差平均降低 **83%**；规划成绩相对冻结 JEPA 世界模型提升 **153%**；八个动力学偏移、四个连续控制环境，每个偏移均有改善。
- **一句话核心结论**：测试阶段持续更新预训练动作条件 JEPA 世界模型的潜动力学预测器；视觉编码器与奖励头保持冻结；稠密回放（dense replay）累积预测窗口；规划既不需要目标图像也不需要在线环境奖励。
- **可复现性**：摘要 / 项目页未在本次核查中确认代码仓库地址；权重情况未核实。
- **引用注意事项**：workshop 预印本；83% / 153% 为论文自报；不要写成 NeurIPS 主会录用。

### 11. "One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models", arxiv 2610.19375

- **状态**：已核验（编号真实存在，标题匹配）
- **URL**：https://arxiv.org/abs/2610.19375 （L1）
- **日期**：2026-10-14（v1）；Comments：9 页 2 图 2 表；**Accepted at the NeurIPS 2026 Workshop on World Models in Physical AI (WM-PAI)**
- **作者**：Joshua Cheung, Zhang He
- **标题（官方记录）**：One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models
- **一句话核心结论**：用冻结解码器把一步预测误差换算到物理单位并拆分编码器表征贡献与预测器贡献；同一批检查点上，首轮之后一步误差与规划成功率的相关系数 r = −0.010；TwoRoom 上 93% 的保真度下降仅换来 −0.7 pp 规划成绩，PushT 上 40% 误差下降换来 +4.9 pp；无解码器的潜漂移指标结论一致；对照实验显示辅助目标带来的保真度提升可被继续训练基线吸收。
- **可复现性**：摘要页面未附代码链接；基准为三个连续控制仿真环境；三组训练种子 + 配对规划种子。
- **引用注意事项**：workshop 预印本；结论针对"用一步预测损失选模型 / 选检查点"的做法，不要扩大为"世界模型预测误差完全无用"。

### 12. "When Does LeJEPA Learn a World Model?", arxiv 2605.26379

- **状态**：已核验
- **URL**：https://arxiv.org/abs/2605.26379 （L1）
- **日期**：v1 2026-05-25；v2 2026-11-09；stat.ML / cs.LG
- **作者 / 机构**：David Klindt, Yann LeCun, Randall Balestriero
- **标题（官方记录）**：When Does LeJEPA Learn a World Model?
- **Comments（L1）**：NeurIPS 2026 camera-ready；52 页 22 图 14 表；代码 https://github.com/klindtlab/lejepa-identifiability
- **一句话核心结论**：在潜变量服从平稳加噪转移的世界类别中，证明 LeJEPA（对齐 + 高斯正则）可从非线性观测线性恢复世界潜变量（线性可辨识性）；高斯是唯一享有该保证的潜分布；并给出近似可辨识性结果；线性正交可辨识性支持最优潜空间规划；实验覆盖 2D 示例到 4096 维潜变量、像素级机器人控制与 ImageNet-X 自然图像。
- **可复现性**：官方仓库 MIT 许可证；150 stars；最近 push 2026-05-27；含仿真与可辨识性证明代码。
- **引用注意事项**：理论保证限定在论文假设的世界类别内；仿真与实验为支撑性证据；引用时标注 NeurIPS 2026 camera-ready（以 ar Comments 为准）。

### 13. "Good Views Are Not Enough: Global Counterexamples for Gaussian-Regularized JEPAs", arxiv 2611.12137

- **状态**：已核验
- **URL**：https://arxiv.org/abs/2611.12137 （L1）
- **日期**：2026-11-09（v1）；cs.LG / cs.AI；30 页 6 图
- **作者**：Anran Xu（**单作者**）
- **标题（官方记录）**：Good Views Are Not Enough: Global Counterexamples for Gaussian-Regularized JEPAs
- **一句话核心结论**：给出全局可证明的反例：在指定软目标下，高斯正则 JEPA 的全局最优仍会保留独立重采样的观测噪声；四状态模型与 512 维模型（完整场景基、谱隙、总体白化）中，池化 Epps-Pulley 正则仍迫使全局最小解保留干扰因素；在匹配 512 标签读出预算、1% 观测噪声下，白化预测 JEPA 场景对齐优于下一 token 预测，但线性读出测试 NLL 高 0.2872 nats/token。
- **可复现性**：摘要页面未附代码链接；理论论文（含小规模数值算例）。
- **引用注意事项**：单作者理论预印本；反例针对特定软目标与模型设定，不要写成"所有 JEPA 必然坍塌 / 必然保留噪声"。

### 14. "Planning from Imitation: Slow Features and On-Policy Data for JEPA World Models", arxiv 2612.22322

- **状态**：已核验（稿件与仓库均为最新、早期状态，见注意事项）
- **URL**：https://arxiv.org/abs/2612.22322 （L1）
- **日期**：2026-12-14（v1）；cs.LG / cs.RO；21 页 12 图 20 表；附视频 ancillary file
- **作者**：Zihao Ren, Shuyuan Zhu, Feiyu Chen, Yajun Qiu, Jinyu Qiu, Jiamu Hu, Zihao Wang, Wanmin Wu
- **标题（官方记录）**：Planning from Imitation: Slow Features and On-Policy Data for JEPA World Models
- **一句话核心结论**：在四个任务上用 LeWM 做对照：当起点与目标位于同一条训练轨迹时模仿策略可大幅胜过规划器；目标来自其他轨迹时 PushT 上两者多数回合失败；原因是潜 L2 距离在短距离之外饱和、预测器对搜索选出的计划过度乐观。所提规划器从模仿策略初始化搜索，用冻结潜空间上的闭式慢特征距离评分，并在自身轨迹上更新预测器与策略；PushT 官方目标解决 84.6%、跨轨迹目标 59.4%，同数据训练的模仿策略为 69.8% / 8.2%。
- **可复现性**：代码 https://github.com/rzh-98/planning-from-imitation （MIT；0 stars；仓库体量约 50 KB；最近 push 2026-12-14；topics: imitation-learning, jepa, lewm, model-based-planning, world-models）。
- **引用注意事项**：2026-12-14 非常新的预印本；仓库为早期骨架，不能视为已完成的复现套件；所有成功率为论文自报；对照基线是同数据模仿策略，不要写成全面超越所有规划方法。

### 15. "Why and How Auxiliary Tasks Improve JEPA Representations", arxiv 2509.12249

- **状态**：已核验
- **URL**：https://arxiv.org/abs/2509.12249 （L1）
- **日期**：v1 2025-09-12；v2 2025-10-19；cs.LG / cs.AI；arxiv 许可证 CC BY 4.0
- **作者**：Jiacan Yu, Siyi Chen, Mingrui Liu, Nono Horiuchi, Vladimir Braverman, Zicheng Xu, Dan Haramati, Randall Balestriero
- **标题（官方记录）**：Why and How Auxiliary Tasks Improve JEPA Representations
- **一句话核心结论**：对"潜动力学联合辅助回归头训练"的 JEPA 变体给出理论刻画；证明 No Unhealthy Representation Collapse 定理——确定性 MDP 中，若转移一致性损失与辅助回归损失同时趋于零，则非等价观测必须映射到不同潜表征；辅助任务锚定表征必须保留的区分；计数环境的受控消融与理论一致，联合训练比分开训练表征更丰富。
- **可复现性**：摘要页面未附代码链接；实验为小规模受控环境。
- **引用注意事项**：理论 + 小实验论文；定理前提为确定性 MDP 等设定，不要外推到随机 / 部分可观测场景。

---

## 二、代码生态核验

> 仓库元数据来自已授权 GitHub 连接器实时查询（创建时间、最近 push、stars、许可证字段）；README / LICENSE 内容为直接读取。最近 push 为仓库默认分支最后一次推送时间，不等于文档最后更新。

### 2.1 Meta / FAIR 官方仓库

| 仓库 | 状态 | 许可证 | 最近 push | 预训练权重 | 训练 / 推理命令 | 备注与成熟度 |
| --- | --- | --- | --- | --- | --- | --- |
| facebookresearch/ijepa | 已核验，存在 | CC BY-NC 4.0（LICENSE 直读，L1） | 2024-05-08（已归档 archived） | 有：ViT-H/14、ViT-H/16-448、IN22K ViT-H、ViT-g IN22K（fbaipublicfiles） | 有：`main.py` / `main_distributed.py` + YAML 配置；README 给出单卡与 SLURM 示例 | I-JEPA 官方代码；成熟但已停止更新；非商业许可 |
| facebookresearch/jepa | 已核验，存在 | CC BY-NC 4.0（LICENSE 直读，L1） | 2025-02-27 | 有：ViT-L/16、ViT-H/16、ViT-H/16-384 主干 + 多数据集探针权重 | 有：`app.main` 预训练、`evals.main` 评估；本地与 submitit 分布式示例 | V-JEPA（v1）官方代码；成熟；非商业许可 |
| facebookresearch/vjepa2 | 已核验，存在 | MIT（代码；README 注明部分第三方组件 Apache-2.0，L1） | 2026-10-29 | 有：HF Hub + fbaipublicfiles；含 V-JEPA 2-AC 检查点 | 有：README 提供预训练 / 微调 / 规划评估命令与配置 | V-JEPA 2 官方代码；活跃；5090 stars |
| facebookresearch/eb_jepa | 已核验，存在 | Apache-2.0（L1） | 2026-07-17 | 以示例 / 骨架为主，非单一旗舰权重发布 | 有示例训练与规划流程 | 官方 JEPA 示例库：图像、视频、动作条件视频、规划；843 stars；定位是教学 / 复现起点 |
| facebookresearch/jepa-wms | 已核验，存在 | CC-BY-NC 4.0（README LICENSE 章节，L1） | 2026-04-11 | 有：HF `facebook/jepa-wms`（JEPA-WM + DINO-WM 基线 + fixed V-JEPA-2-AC）；数据集 HF `facebook/jepa-wms`；支持 torch.hub 加载 | 有：训练 `app.main` / `app.main_distributed`；评估 `evals.main`；README 含环境配置、数据下载、规划评估命令 | 对应论文 arxiv 2512.24497（Terver, Yang, Ponce, Bardes, LeCun）；542 stars；非商业许可 |
| facebookresearch/robo_jepa | 已核验，存在 | 许可证字段未识别（NOASSERTION，L1） | 2026-10-09 | 本次未逐项核实权重清单 | README 为 OSS of roboJEPA；具体命令需打开仓库核对 | 2026-10 新仓库；118 stars；早期；引用前须读 LICENSE |
| facebookresearch/td_jepa | 已核验，存在 | 许可证字段未识别（NOASSERTION，L1） | 2025-12-22 | 本次未逐项核实权重清单 | TD-JEPA 零样本 RL 训练 / 评估框架 | 86 stars；定位为复现论文实验的框架；许可证需单独核实 |

### 2.2 LeCun – Balestriero / Balestriero 生态

| 仓库 | 状态 | 许可证 | 最近 push | 权重 / 安装 | 备注与成熟度 |
| --- | --- | --- | --- | --- | --- |
| galilai-group/lejepa | 已核验，存在（论文摘要旧链接 `rbalestr-lab/lejepa`，GitHub 检索未定位到该账号独立仓库，疑为改名 / 重定向） | CC BY-NC 4.0（LICENSE 直读，L1） | 2026-01-25 | `pip install lejepa`；MINIMAL.md 最小样例；未提供大型预训练权重表 | LeJEPA 公开官方镜像；1452 stars；非商业许可 |
| lucas-maes/le-wm | 已核验，存在（LeWM 官方代码，论文 HTML 内 "here" 链接，L1） | MIT | 2026-05-26 | 项目主页 https://le-wm.github.io/ ；仓库含训练与规划代码 | 4748 stars；LeWM 对应仓库；成熟度在 2026 WM 项目中较高 |
| klindtlab/lejepa-identifiability | 已核验，存在（论文 Comments 代码链接，L1） | MIT | 2026-05-27 | 仿真 + 证明代码；非预训练模型仓库 | 150 stars；对应论文 2605.26379 |
| galilai-group/stable-worldmodel | 已核验，存在 | MIT | 2026-10-02 | 世界模型研究 / 评估平台，非单篇论文配套权重 | 2361 stars；相关基础设施，文档引用时应说明平台定位 |
| galilai-group/llm-jepa | 已核验，存在 | Apache-2.0 | 2026-04-15 | 本次未核实权重清单 | 381 stars；语言模型方向 JEPA |
| galilai-group/cjepa | 已核验，存在 | 许可证字段未识别 | 2026-07-21 | 本次未核实 | 274 stars；引用前须读 LICENSE |
| galilai-group/stable-pretraining | 已核验，存在（依赖库，背景信息） | MIT | 2026-12-26 | 预训练骨架封装 | LeJEPA / LeWM 脚本底层依赖之一；417 stars |

### 2.3 论文配套的第三方 / 作者仓库（本次可在 GitHub 实际打开）

| 仓库 | 对应论文 | 许可证 | 最近 push | 权重 | 成熟度备注 |
| --- | --- | --- | --- | --- | --- |
| franfj/agentic-jepa | Agentic-JEPA（预印本，见 §1.6） | MIT | 2026-04-07 | 无预训练权重；从零训练输出 `best.pt` | 7 stars；自建合成文本环境；基准规模小 |
| tcouso/Skill-JEPA | Skill-JEPA 2611.26825 | **未检测到 LICENSE** | 2026-11-19 | 无权重清单 | 0 stars；早期；商用前必须核实授权 |
| rzh-98/planning-from-imitation | 2612.22322 | MIT | 2026-12-14 | 无权重清单 | 0 stars；约 50 KB 骨架；非常新 |
| kevinghst/H-JEPA | H-JEPA 2610.06805（见 §3.1） | MIT | 2026-12-04 | 媒体称代码与权重开源（L3）；权重清单需打开仓库 README 复核 | 270 stars；第三方教程标注为官方配套仓库 |
| HaoranZhuExplorer/AD-E2E-JEPA | 2609.34085（见 §3.2） | Apache-2.0 | 2026-10-24 | 本次未核实权重清单 | 87 stars；自动驾驶 NAVSIM 设定 |

### 2.4 2026 年其他可打开的 JEPA / 世界模型开源项目（社区或学生实现，**非官方 Meta / LeCun 仓库**）

| 仓库 | 定位（仓库自述，L2） | 许可证 | 最近 push | Stars | 成熟度备注 |
| --- | --- | --- | --- | --- | --- |
| ginwind/VLA-JEPA | 仓库自述 "ECCV 2026"，潜世界模型增强 VLA | Apache-2.0 | 2026-09-29 | 652 | 会议标注为仓库自述，引用前需在论文集核实；非 Meta 官方 |
| act-jepa/act-jepa | ACT-JEPA 策略表征学习 | MIT | 2026-06-24 | 8 | 体量小；早期 |
| banban3forever/Demo-JEPA | 演示 / 复现方向 | Apache-2.0 | 2026-05-21 | 25 | 早期 |
| NoctYang/Auto-JEPA | 自动化 JEPA 方向 | MIT | 2026-07-24 | 26 | 仓库约 3 KB；骨架阶段 |
| adept-thu/ActWorld-JEPA | 动作条件 JEPA 世界模型与潜规划；NAVSIM v1/v2、nuScenes | Apache-2.0 | 2026-12-19 | 109 | 自动驾驶方向；非官方 |
| HappyFox001/CleanJepa | 纯 PyTorch 精简复现（LeWM、LpWM、I-JEPA、V-JEPA、DINO-WM） | MIT | 2026-12-26 | 875 | **第三方社区复现**，与论文结果未必一致；不可标注为官方代码 |
| latent-horizon/pytorch-world | PyTorch 世界模型库（topics: jepa, world-models, vlm, robotics） | Apache-2.0 | 2026-12-22 | 9 | 早期；这是本次检索中与 PyPI 名 `torch-world` 对应的仓库 |

### 2.5 关于 "torch-world / xwm" 与 DINO-WM 官方仓库的检索结论

- **未发现** `facebookresearch` 组织下名为 `torch-world`、`xwm` 的 JEPA 世界模型仓库；名称最接近的公开库为 `latent-horizon/pytorch-world`（Apache-2.0，2026-12-22 仍在更新，9 stars）。文档若需要引用 WM 工具库，应使用该仓库真实 slug，不要杜撰 `facebookresearch/torch-world`。
- 任务清单中的 `apple/ml-dino-wm` **未在 GitHub 检索到该 slug**；DINO-WM（论文 arxiv 2411.04983）公开代码可见于社区镜像（如 `gaoyuezhou/dino_wm`，MIT，646 stars；`anon-dino-wm/dino-wm-codebase`）；官方 Apple 代码发布状态须对照 DINO-WM 原论文页面确认后再引用。`facebookresearch/jepa-wms` 仓库内提供的是作者复现的 DINO-WM 基线权重与代码。
- 其他清单名称核查结果：未定位到名为 "Demo-JEPA 官方仓库" 之外的同名官方项目；"Auto-JEPA"、"ACT-JEPA" 均为上表中小体量社区仓库。

---

## 三、2026 年 9–12 月补充进展与 AMI Labs 动态

> 仅收录可在 arxiv / GitHub 打开或可由官方页面交叉印证的条目；媒体数字一律标注 L3。

### 3.1 H-JEPA（分层世界模型，AMI 参与）

- **URL**：https://arxiv.org/abs/2610.06805 （L1）；代码 https://github.com/kevinghst/H-JEPA （L1）；项目页 https://h-jepa.com/ （L2）
- **日期**：2026-10-05（v1）
- **作者 / 机构**：Wancong Zhang, Basile Terver, Michael Rabbat, Yann LeCun, Randall Balestriero；NYU、Advanced Machine Intelligence (AMI)、INRIA Paris、Brown University
- **结论**：端到端训练多层动作条件 JEPA，各层在自身潜空间预测更远时序；规划自顶向下，上层预测状态作为下层子目标；Visual AntMaze 上三层层级结构成功率 **18% → 73%**，且规划计算量更低；DROID 真实机器人视频上经逆动力学监督扩展。
- **注意事项**：18%/73% 为摘要自报；仓库权重是否完整需读 README 复核；媒体报道（36kr / AI TNT，L3）称代码与权重全部开源。

### 3.2 AD-E2E-JEPA（自动驾驶端到端 JEPA）

- **URL**：https://arxiv.org/abs/2609.34085 （L1）；代码 https://github.com/HaoranZhuExplorer/AD-E2E-JEPA （L1）
- **日期**：2026-09-28（v1）
- **作者 / 机构**：Haoran Zhu, Wancong Zhang, Yann LeCun, Anna Choromanska；NYU；媒体标注作者同时隶属 AMI Labs（L3，需以论文 HTML  affiliation 为准）
- **结论**：在零样本目标引导规划设定下评估 LeWM、DINO-WM、JEPA-WM；所提 SIGReg 正则可学习投影器把规划补丁数减少 16×、嵌入维度减少 4×，实现 **100× 推理加速**；不训练驾驶策略，世界模型自身在 20 米目标上平均位移 4.0 / 2.8 米（256 / 8192 候选轨迹）；NAVSIMv2 目标条件零样本规划 67.3 / 72.9 EPDMS（乘性安全指标）；自监督预训练投影器使下游模仿学习从 80.2 提升到 85.4 EPDMS。
- **注意事项**：加速倍数与 EPDMS 为论文自报；论文为预印本。

### 3.3 SpecWM（谱对齐世界模型）

- **URL**：https://arxiv.org/abs/2610.15429 （L1）；v1 2026-10-11，v2 2026-10-14
- **作者**：Holger Molin, William Peng, Marco Bagatella, Randall Balestriero
- **结论**：用目标相似度核显式指定编码器应保留的观测关系；全局最优、线性可恢复性与干扰不变性有理论刻画；CEM 规划成功率相对 LeWM：OGBench Cube 52% → 68%，OGBench Scene 49% → 77%，CALVIN 29% → 51%。
- **注意事项**：预印本；基准与数字为论文自报。

### 3.4 CTWM（通勤时间保持世界模型）

- **URL**：https://arxiv.org/abs/2610.01373 （L1）；v1 2026-10-01，v2 2026-12-01
- **作者**：Michael Hauri, Peter Buttaroni, Fabian A. Mikulasch, Friedemann Zenke
- **结论**：JEPA 风格世界模型，含潜位移预测器与对数行列式正则防坍塌；理论上在确定性动力学、预测器不动点处恢复正确缩放的拉普拉斯表征；若干连续目标到达基准上匹配或超过 LeWM，参数仅为一半。
- **注意事项**：预印本；理论命题限定确定性动力学设定。

### 3.5 AP-JEPA（各向异性预测器 + PairSIGReg）

- **URL**：https://arxiv.org/abs/2612.24874 （L1）；2026-12-15（v1）
- **作者**：Carmen Wang, Xin Gao
- **结论**：闭式各向异性预测器把损失拆为旋转不变的子空间选择项与跨串扰项；PairSIGReg 联合正则连续嵌入；六个动力学 / 图像基准上平均 MCC 0.636 → 0.778，线性读出 R² = 0.902；在冻结 I-JEPA / V-JEPA 上仅优化跨串扰项，单坐标 R² 从 0.10 提升到 0.81；加入 LeWM 后原生 MCC 与目标图像规划成功率均改善。
- **注意事项**：非常新的预印本；数字为论文自报。

### 3.6 Short Hops, Long Plans（免训练长时序规划）

- **URL**：https://arxiv.org/html/2612.11606v1 （L1）；2026-12-07（v1，cs.RO）
- **作者**：Tal Oved, Lior Wolf；Tel Aviv University
- **结论**：复现 Hamiltonian JEPA 发现 PushT 成功率随目标距离从 25 步 92% 降到 50 步 31%、75 步 17%；改用离线数据图 + 世界模型只规划短跳转，免训练把 HamJEPA 50 步配对回合成功率 29% → 70%、75 步 15% → 63%（三个种子）；同设置可迁移到 LeWM 与 Sub-JEPA。
- **注意事项**：arxiv HTML 标注代码见 GitHub（具体 slug 本次未打开核验）；预印本。

### 3.7 ACTS-WM（时间序列动作条件世界模型）

- **URL**：https://arxiv.org/abs/2610.37963 （L1）；2026-10-27（v1）
- **作者**：Chia-Han Kuo, Chengshuai Zhao, Huan Liu, Lo Pang-Yun Ting
- **结论**：无需显式动作标注，从时间序列转移中推断潜动作；JEPA 编码器 + 动作条件世界模型，在 4 类任务、22 个数据集上改善下游表现。
- **注意事项**：预印本；非视觉机器人方向，文档归入"JEPA 跨模态扩展"小节更准确。

### 3.8 AMI Labs（Advanced Machine Intelligence）状态核查

- **可证实内容（L1 / L2）**：截至 2026-12-27，公开可检索的 AMI 相关产出为研究论文：H-JEPA（2610.06805，作者机构含 AMI）；AD-E2E-JEPA（2609.34085，媒体标注 AMI affiliation）。AMI 团队在 H-JEPA 中署名的 Michael Rabbat 为世界模型方向作者之一。
- **未证实内容（L3，不得写成事实）**：
  - 融资金额与估值：中文媒体（36kr、AI TNT）称 2026 年 3 月完成 10.3 亿美元融资、投前估值 35 亿美元；DailySynapse 2026-12-25 报道称公司正寻求以 35 亿美元估值融资 5.86 亿美元、尚无在售产品。两组数字来源为媒体，本备忘录未取得公司官方融资文件，引用时必须标注"媒体报道，未经官方核实"。
  - **未在本次核查中发现 AMI 面向公众的商业模型 / 产品入口**；文档不要写"AMI 已发布商用世界模型产品"。
  - 关于 LeCun 在 AMI 的职务（执行董事长）、CEO（Alexandre LeBrun）、首席科学家（谢赛宁）等组织信息，均来自 L3 媒体，正式材料引用前应核对 AMI 官方页面。

---

## 四、可安全写入学习文档的事实清单

1. **概念谱系（可直接写）**：LeCun 2022 立场论文提出分层 JEPA 与预测世界模型蓝图 → I-JEPA（图像自监督）→ V-JEPA（视频自监督）→ V-JEPA 2（理解 / 预测 / 规划，含动作条件 V-JEPA 2-AC）→ LeJEPA（SIGReg，图像自监督表征）→ LeWM（像素端到端世界模型）→ 2026 年规划、可辨识性、测试时适配等方向。
2. **可直接引用的稳定标识**（编号 + 标题以 §一 各条官方记录为准）：
   - OpenReview BZ5a1r-kVsf；arxiv 2301.08243；2404.08471；2506.09985；2511.08544；2603.19312；2611.26825；2611.31216；2610.00722；2610.19375；2605.26379；2611.12137；2612.22322；2509.12249。
3. **官方仓库与许可证（§2.1、§2.2）**：Meta 系 `facebookresearch/ijepa`、`jepa`、`vjepa2`、`eb_jepa`、`jepa-wms`、`robo_jepa`、`td_jepa`；LeCun/Balestriero 系 `galilai-group/lejepa`、`lucas-maes/le-wm`、`klindtlab/lejepa-identifiability`。
4. **许可区分可直接写**：I-JEPA / V-JEPA v1 / LeJEPA / jepa-wms 为 CC BY-NC 4.0（非商业）；V-JEPA 2 代码 MIT；eb_jepa、le-wm、多数新研究仓库为 MIT 或 Apache-2.0；许可证缺失的仓库（Skill-JEPA、robo_jepa、td_jepa、cjepa）须单独核实。
5. **可带限定条件引用的论文数字**：凡 §一中标注"摘要原文"的数字（如 LeJEPA 79% ViT-H/14 线性探针；Skill-JEPA 42→62、0.4→38；LeWM ~15M、单 GPU 数小时、48×；JEPA-TTT 83%、153%；Planning from Imitation 84.6 / 59.4 vs 69.8 / 8.2），可引用，但必须同时写明"论文自报结果、未经本备忘录独立复现"及限定协议（冻结主干、特定基准、特定种子设定）。
6. **会议 / 工作坊身份可直接写**：2605.26379 为 NeurIPS 2026 camera-ready（arxiv Comments）；2610.00722 与 2610.19375 为 NeurIPS 2026 WM-PAI Workshop 论文；其余 2026 稿件为预印本。
7. **方法定位可直接写**：V-JEPA 2-AC 是潜空间动作条件世界模型；LeJEPA 的核心正则是 SIGReg；PolarReg 是对 SIGReg 的批评性改进；Agentic-JEPA 是合成文本环境上的小样本世界模型规划实验。

## 五、必须删除或改写的可疑说法清单

1. **"I-JEPA, CVPR 2023"** → arxiv Comments 标注 ICCV 2023；仓库 README 的 "CVPR-23" 与之冲突。核对论文集前不要写 CVPR；最稳妥写法：只引 arxiv 2301.08243，或写 ICCV 2023。
2. **"Agentic-JEPA 是已正式发表 / 有 arxiv 编号的论文"** → 单作者作者站点预印本；无 arxiv ID、无会议录用；README 引用编号仍是占位符。
3. **Agentic-JEPA 的 "40%" 指标** → 在可读取摘要与表格中未定位出处；删除，或先在 PDF 正文找到原句与表头再使用。
4. **Agentic-JEPA 环境数量 / 训练-测试划分** → 摘要 17（10/7）、README 13（8/5）、Table 7 列 12 行，三处不一致；文档写"若干自建合成文本环境"，不要写死数量。
5. **把 LeWM 的 "15M 参数、单 GPU 数小时、48 倍加速" 写成已验证事实** → 这些是摘要自述；应表述为"论文报告 ~15M 参数、单 GPU 数小时训练、相对基础模型世界模型最高 48× 规划加速"，并标注预印本、未独立复现。
6. **把 LeJEPA "79% 准确率、约 50 行代码" 泛化到所有模型 / 任务** → 79% 限定 ImageNet-1K 预训练、冻结主干线性探针、ViT-H/14；50 行指核心实现代码，不含数据加载与训练框架。
7. **"V-JEPA 2-AC 训练出了通用机器人策略 / VLA 模型"** → 它是后训练的潜动作条件世界模型，做目标条件零样本规划；不产出动作策略；无目标环境机器人数据、无任务专项奖励。
8. **杜撰仓库 slug**：`facebookresearch/torch-world`、`facebookresearch/xwm`、`apple/ml-dino-wm` 均未核实存在；对应公开库为 `latent-horizon/pytorch-world`；DINO-WM 代码以原论文页面与社区镜像为准。
9. **"AMI Labs 已发布商业世界模型产品 / 官方模型权重"** → 本次仅核实到 AMI 署名的研究预印本与开源仓库；产品入口、融资金额、估值、团队职务均为 L3 媒体，正式文档须标注"媒体报道待官方核实"或不写。
10. **把 2612.22322（Planning from Imitation）描述为可直接复现的成熟项目** → 论文与仓库均为 2026-12-14 最新状态，仓库约 50 KB 骨架；结果为论文自报。
11. **把第三方仓库标注为官方**：CleanJepa、VLA-JEPA、ActWorld-JEPA、Demo-JEPA、Auto-JEPA、ACT-JEPA 等均非 Meta / LeCun 官方代码；引用时注明社区实现。
12. **Skill-JEPA 仓库"开源可自由使用"** → 仓库未检测到 LICENSE；在补齐许可证信息前，不要承诺复用 / 商用权利。
13. **理论结论过度外推**：2611.12137 的反例、2509.12249 的坍塌定理、2605.26379 的可辨识性保证都有明确前提（指定软目标、确定性 MDP、特定世界类别）；不要写成无条件成立的普遍结论。
14. **workshop 论文写成主会录用**：JEPA-TTT（2610.00722）与 2610.19375 均为 NeurIPS 2026 workshop，不要简写为 "NeurIPS 2026 论文"。

---

## 六、核验统计

### 6.1 论文（15 条）

| 状态 | 数量 | 条目 |
| --- | --- | --- |
| 已核验 | 14 | §1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 1.8, 1.9, 1.10, 1.11, 1.12, 1.13, 1.14, 1.15 |
| 部分核验 | 1 | §1.6 Agentic-JEPA（预印本真实；无 arxiv/会议；40% 数字出处未定位；环境数量不一致） |
| 未找到 | 0 | — |
| 疑似不存在 | 0 | — |

### 6.2 代码仓库

- Meta / FAIR 官方：7 个全部在 GitHub 打开核实（§2.1）。
- LeCun–Balestriero 生态：6 个核实存在（§2.2）；旧 slug `rbalestr-lab/lejepa` 未能独立定位，疑为重定向。
- 论文配套作者仓库：5 个核实存在（§2.3）。
- 其他 2026 社区项目：7 个可打开记录（§2.4）。
- 未核实 slug：`apple/ml-dino-wm`；`facebookresearch/torch-world`、`facebookresearch/xwm` 不存在于检索结果。

### 6.3 补充进展

- 收录 7 篇 2026-09 至 2026-12 论文（§3.1–3.7）+ 1 条 AMI Labs 公司状态核查（§3.8）。

### 6.4 本次核查未能完成 / 需后续补查的事项

1. Agentic-JEPA PDF 正文中 "40%" 的确切原句与表头；仓库 README 与论文环境数量差异的原因。
2. `rbalestr-lab/lejepa` 在浏览器中的真实跳转目标；Skill-JEPA、robo_jepa、td_jepa、cjepa 的许可证全文。
3. H-JEPA 仓库权重清单完整性；2612.11606 的 GitHub 仓库 slug；各新仓库 README 中复现命令与依赖锁定情况。
4. AMI 官方网站 / 官方招聘与产品页面的一手核对；融资与团队职务以官方披露为准。
