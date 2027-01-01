# JEPA 学习资源盘点（resources-summary.md）

- 盘点日期：2026-12-27
- 资源目录：`./resources.jsonl`（严格 JSONL，每条 18 个字段）
- 证据等级：`page_verified` = 本次实际打开页面核验；`abstract_only` = 仅搜索结果/第三方清单可见，正文未打开；`inaccessible` = 链接存在但被登录墙或站点策略拦截。
- 语言：表格「语言」列依据正文判定；未标注者为英文。

## 一、总体统计

| 指标 | 数值 |
| --- | --- |
| 资源总数 | 40 |
| page_verified | 13 |
| abstract_only | 26 |
| inaccessible | 1 |
| 中文资源条数 | 11 |
| official_blog | 4 |
| talk_video | 6 |
| course | 2 |
| tutorial_article | 5 |
| code_walkthrough | 7 |
| chinese_resource | 11 |
| survey | 4 |
| book | 1 |

## 二、分组资源表

### 1. 官方 / 一手博客（official_blog）

| ID | 标题 | 作者/机构 | 年份 | 类型 | 语言 | 证据等级 | 适合读者 | 一句话说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R001 | I-JEPA: The first AI model based on Yann LeCun's vision for more human-like AI | Meta AI Research (FAIR) | 2023 | blog | 英文 | page_verified | 入门 | 官方 I-JEPA 发布文，讲图像表征空间预测的动机与结果，配套官方代码。 |
| R002 | V-JEPA: The next step toward Yann LeCun's vision of advanced machine intelligence (AMI) | Meta AI Research (FAIR) | 2024 | blog | 英文 | page_verified | 入门 | 官方 V-JEPA 发布文，视频特征预测路线，无需文本/负样本/像素重建。 |
| R003 | Introducing the V-JEPA 2 world model and new benchmarks for physical reasoning | Meta AI Research (FAIR) | 2025 | blog | 英文 | inaccessible | 进阶 | V-JEPA 2 官方世界模型博客；页面有登录墙，信息由论文与仓库交叉印证。 |
| R004 | Yann LeCun on a vision to make AI systems learn and reason like animals and humans | Meta AI / Yann LeCun | 2022 | blog | 英文 | page_verified | 零基础 | JEPA 的上游愿景：模块化自主智能架构与世界模型，先读它建立全局图景。 |

### 2. 讲座 / 演讲视频（talk_video）

| ID | 标题 | 作者/频道 | 年份 | 类型 | 语言 | 证据等级 | 适合读者 | 一句话说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R005 | A Path Towards Autonomous Machine Intelligence (LeCun lecture) | Yann LeCun | 2023 | video | 英文 | abstract_only | 进阶 | 立场论文配套讲座；YouTube 被策略拦截，标题年份来自资源清单。 |
| R006 | Objective-Driven AI: Towards AI systems that can learn, remember, reason, and plan | Yann LeCun | 2024 | video | 英文 | abstract_only | 进阶 | 目标驱动视角下的记忆、推理、规划与世界模型讲座。 |
| R007 | Self-Supervised Learning, JEPA, World Models, and the future of AI | Yann LeCun | 2025 | video | 英文 | abstract_only | 入门 | 2025 专题讲座，串联自监督学习、JEPA 与世界模型。 |
| R008 | Yann LeCun on Meta AI, Open Source, Limits of LLMs, AGI, and the Future of AI (Lex Fridman #416) | Lex Fridman Podcast / Yann LeCun | 2024 | video | 英文 | abstract_only | 零基础 | 长访谈，理解 LeCun 押注世界模型、对纯 LLM 路线的判断与争议。 |
| R009 | JEPA, A Path Towards Autonomous Machine Intelligence (Paper Explained) | Yannic Kilcher | 2022 | video | 英文 | abstract_only | 入门 | 立场论文逐段讲解，适合读论文前先搭框架；解说者个人理解需与原文核对。 |
| R010 | V-JEPA: Revisiting Feature Prediction (Explained) | Yannic Kilcher | 2024 | video | 英文 | abstract_only | 入门 | V-JEPA 论文机制拆解：tubelet 掩码、表征预测、冻结骨干评估。 |

### 3. 课程 / 讲义（course）

| ID | 标题 | 作者/机构 | 年份 | 类型 | 语言 | 证据等级 | 适合读者 | 一句话说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R011 | Artificial Neural Networks and Deep Learning — JEPA class notes and slides (Insper, 2026.2) | Insper | 2026 | course | 英文 | page_verified | 入门 | 大学课程讲义：I-JEPA 四部件 + V-JEPA/V-JEPA 2 关键数字，附课程视频入口。 |
| R012 | Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence | Anna Dawid, Yann LeCun | 2023 | article | 英文 | page_verified | 研究者 | Les Houches 暑期学校讲义，能量模型、潜变量模型与分层 JEPA 的形式化推导。 |

### 4. 图文教程 / 解读文章（tutorial_article）

| ID | 标题 | 作者/频道 | 年份 | 类型 | 语言 | 证据等级 | 适合读者 | 一句话说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R013 | JEPA Architecture Explained: How LeCun's World Model Works | DataCamp | 2026 | article | 英文 | page_verified | 入门 | JEPA 家族对比长文：I/V/V2/LeJEPA/VL/2.1 的定位、数据类型与开源情况表。 |
| R014 | Meta AI's I-JEPA, Image-based Joint-Embedding Predictive Architecture, Explained | Akruti Acharya, Encord | 2023 | article | 英文 | page_verified | 入门 | I-JEPA 组件图文拆解：上下文块、目标块、EMA 编码器、窄预测器。 |
| R015 | World Models & JEPA: A Tutorial Based on Yann LeCun's Talk | Dimitris Kokoutsidis, Axelar | 2026 | article | 英文 | page_verified | 进阶 | 讲座拆成 15 个有序模块，含两个已验证可运行 Python 演示。 |
| R016 | A Guided Tour of the Joint-Embedding Predictive Architecture | Patrick Nicolas (Substack) | 2026 | article | 英文 | abstract_only | 入门 | JEPA 概念导览；页面不被抓取，深度与代码情况待复核。 |
| R017 | Joint Embedding Predictive Architecture (JEPA) — AI Wiki entry | AI Wiki | 2026 | article | 英文 | page_verified | 入门 | 结构化百科条目与家族模型、许可证、基准汇总，附 41 条参考文献。 |

### 5. 代码 walkthrough / 开源仓库（code_walkthrough）

| ID | 标题 | 作者/机构 | 年份 | 类型 | 语言 | 证据等级 | 适合读者 | 一句话说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R019 | facebookresearch/ijepa — Official PyTorch code for I-JEPA | Meta AI FAIR | 2023 | notebook | 英文 | abstract_only | 研究者 | I-JEPA 官方训练/评估代码与检查点；GitHub 被拦截，许可证 CC BY-NC 4.0。 |
| R020 | facebookresearch/jepa — Official PyTorch code for V-JEPA | Meta AI FAIR | 2024 | notebook | 英文 | abstract_only | 研究者 | V-JEPA 官方代码，视频掩码、预测器与冻结探针评估流程；非商业许可。 |
| R021 | facebookresearch/vjepa2 — Official code and demo notebook for V-JEPA 2 / 2-AC | Meta AI FAIR | 2025 | notebook | 英文 | abstract_only | 进阶 | 官方仓库 + vjepa2_demo.ipynb，PyTorch/HF 双方式加载、抽嵌入、预测动作；MIT 为主。 |
| R022 | rbalestr-lab/lejepa — LeJEPA code package and SIGReg implementation | R. Balestriero, Y. LeCun | 2025 | notebook | 英文 | abstract_only | 研究者 | SIGReg 反坍缩目标实现，单一超参数；理论性强，社区复现尚新。 |
| R023 | torch-world (PyTorch World) — JEPA implementations with example notebooks | PyTorch World maintainers | 2026 | notebook | 英文 | page_verified | 进阶 | 第三方综合库：多 JEPA 变体共享模块 + vision/action/vqa 示例 notebook；Apache-2.0。 |
| R024 | The Annotated JEPA — from-scratch annotated walkthrough with training loop | Elon Litman | 2026 | article | 英文 | page_verified | 进阶 | 逐部件教学实现，覆盖 I-JEPA、V-JEPA 2、LeJEPA，落到可运行训练循环。 |
| R025 | lucas-maes/le-wm — LeWorldModel (LeWM) end-to-end pixel JEPA world model | L. Maes, Q. Le Lidec, D. Scieur, Y. LeCun, R. Balestriero | 2026 | notebook | 英文 | abstract_only | 研究者 | 单 GPU 可训的轻量动作条件世界模型基线；代码许可证需仓库内复核。 |

### 6. 中文资料（chinese_resource）

| ID | 标题 | 作者/UP 主 | 年份 | 类型 | 语言 | 证据等级 | 适合读者 | 一句话说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R026 | LeCun 的 AI 蓝图：JEPA 这个词从哪来｜JEPA 论文精读 | B 站 UP 主（未标注） | 2026 | video | 中文 | abstract_only | 进阶 | 立场论文中文精读：六模块、能量模型、防坍缩准则与分层 JEPA。 |
| R027 | V-JEPA 入门①｜不画像素，只猜"意思"：5 分钟看懂 JEPA 核心思想 | B 站 UP 主（未标注） | 2026 | video | 中文 | abstract_only | 零基础 | 动画讲表征预测、表征坍缩与 EMA 目标编码器；比喻非论文实验。 |
| R028 | JEPA 论文精读｜JEPA 遇上语言，VL-JEPA 与 LLM-JEPA 能省多少？ | B 站 UP 主（未标注） | 2026 | video | 中文 | abstract_only | 进阶 | 语言方向 JEPA：答案嵌入预测、JEPA 损失叠加与受控对比指标。 |
| R029 | JEPA 论文精读 | Meta AI｜I-JEPA：不依赖数据增强的联合嵌入预测架构 | B 站 UP 主（未标注） | 2026 | video | 中文 | abstract_only | 进阶 | I-JEPA 消融、多块掩码与 EMA 防坍缩中文拆解，附关键探测数字。 |
| R030 | 【论文精读】Human-JEPA：从人体感知到未来预测 | AVCLab@JLU | 2026 | video | 中文 | abstract_only | 研究者 | 人体动作理解方向的 JEPA 衍生专题；非通用入门材料。 |
| R031 | JEPA 前传：运动、内容与图像世界模型（MC-JEPA × IWM）｜JEPA 论文精读 | B 站 UP 主（未标注） | 2026 | video | 中文 | abstract_only | 研究者 | 补全 I-JEPA 到 V-JEPA 的过渡：运动/内容解耦与图像世界模型。 |
| R032 | 刚炮轰完 GPT 模式，杨立昆推出首个"世界模型"（智东西，澎湃转载） | 智东西 / 澎湃新闻 | 2023 | article | 中文 | abstract_only | 零基础 | I-JEPA 发布语境的中文通俗报道，含训练成本与少样本分类介绍。 |
| R033 | 杨立昆又来泼冷水：是时候放弃生成式、放弃 RL 了（演讲译介） | 36 氪 | 2026 | article | 中文 | abstract_only | 入门 | 生成式世界模型与 JEPA 路线对比；译介稿件，技术定义需回立场论文。 |
| R034 | "彻底解决 JEPA"意味着什么，世界模型迎来突破？ | 虎嗅网 | 2026 | article | 中文 | abstract_only | 入门 | 2026-12 社区热点梳理：JEPA 表征预测与机器人决策的关系及公开回应。 |
| R035 | Yann LeCun 万字演讲：「预测像素」是伪命题，JEPA 也并非凭空而来 | ZAKER 新闻（编译） | 2026 | article | 中文 | abstract_only | 入门 | 长篇中文编译稿，对比仿真/视频生成/物理引擎/JEPA 四条世界模型路线。 |
| R036 | 「反事实」世界模型：杨立昆 JEPA 新作重点说了啥？ | 新浪财经 / 搜狐转载 | 2026 | article | 中文 | abstract_only | 研究者 | 反事实预测与残差复用解读，机械手等环境 R² 改善；论文编号待补。 |

### 7. 综述 / Survey（survey）

| ID | 标题 | 作者/机构 | 年份 | 类型 | 语言 | 证据等级 | 适合读者 | 一句话说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R037 | A Comprehensive Survey on World Models for Embodied AI | X. Li, X. He, L. Zhang 等（南开等） | 2025 | survey | 英文 | page_verified | 研究者 | 具身世界模型三轴分类与数据指标梳理；JEPA 作为 latent 路线纳入对照。 |
| R038 | Understanding World or Predicting Future? A Comprehensive Survey of World Models | J. Ding, Y. Zhang 等（清华 BNRist 等） | 2024 | survey | 英文 | abstract_only | 研究者 | 世界模型早期综合综述；版本早于 V-JEPA 2 / LeJEPA / VL-JEPA。 |
| R039 | Predicting representations, modeling worlds, recovering causes: critical review of JEPA, world models, causal representation learning | W. C. Ng, Q. Xie 等（Xiamen University Malaysia 等） | 2026 | survey | 英文 | abstract_only | 研究者 | 区分预测/控制/干预三种充分性标准，澄清三条研究脉络的边界。 |
| R040 | A Step Toward World Models: A Survey on Robotic Manipulation | P.-F. Zhang, Y. Cheng 等（同济等） | 2025 | survey | 英文 | abstract_only | 研究者 | 机器人操作世界模型综述，含 RSSM 与分层 JEPA 的位置讨论。 |

### 8. 书籍 / 长文章节（book）

| ID | 标题 | 作者 | 年份 | 类型 | 语言 | 证据等级 | 适合读者 | 一句话说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R018 | World Models 101 — Chapter 7: What Is JEPA, and Why Not Predict Pixels? | Nilushanan Kulasingham | 2026 | book | 英文 | page_verified | 零基础 | 在线书籍 JEPA 专章，通俗讲嵌入预测回避不可预测细节，附原始论文出处。 |

## 三、零基础学习顺序建议

按「官方博客 → 直观视频 → 代码 walkthrough → 论文 / 综述」递进，中文材料可穿插在前两阶段。

1. **建立背景与动机（零基础）**
   - R004（Meta/LeCun 2022 愿景博客）→ R018（World Models 101 第 7 章，通俗类比）→ R008（Lex Fridman 访谈，了解路线之争）。
2. **理解 JEPA 基本方法（入门）**
   - R001（I-JEPA 官方博客）→ R014（Encord I-JEPA 图文拆解）→ R027（B 站 V-JEPA 入门①，中文动画直觉）→ R010（Yannic Kilcher V-JEPA 讲解）→ R002（V-JEPA 官方博客）。
3. **搭家族地图与课程化复习（入门→进阶）**
   - R013（DataCamp 家族对比表）→ R017（AI Wiki 条目，查名词与版本）→ R011（Insper 课程讲义与幻灯片）。
4. **动手读实现（进阶）**
   - R024（The Annotated JEPA，逐部件教学代码）→ R023（torch-world 多变体 notebook 对比）→ R019（I-JEPA 官方仓库）→ R020（V-JEPA 官方仓库）→ R021（V-JEPA 2 官方 demo notebook）。
5. **深入理论与最新研究（研究者）**
   - R012（Dawid & LeCun 能量模型讲义）→ R005 / R009（立场论文讲座与解读）→ R022（LeJEPA / SIGReg）→ R025（LeWM 端到端世界模型）→ R037–R040（世界模型综述，定位 JEPA 在机器人与因果表征中的位置）。
6. **中文补充阅读（任意阶段）**
   - 概念不清时看 R026、R031；关注语言多模态看 R028；跟踪最新热点看 R033、R034、R035、R036。

## 四、未找到或存疑项（notes）

- **AMI Labs 官方博客 / 官方文档**：本次检索未发现可稳定访问的 AMI Labs 一手技术博客；公开信息主要来自媒体报道（R034 同类）与 LeCun 讲座。后续如官网开放需补录。
- **JEPA 专属纸质教材**：未发现以 JEPA 为主题的正式出版书籍；R018 为在线书籍章节，R012 为课程讲义，R037–R040 为综述。
- **GitHub 仓库证据**：`facebookresearch/ijepa`、`facebookresearch/jepa`、`facebookresearch/vjepa2`、`rbalestr-lab/lejepa`、`lucas-maes/le-wm` 在当前环境被合规策略拦截，代码存在性、许可证与 README 细节由论文摘要、Hugging Face 模型卡、PyPI 元数据及 AI Wiki 交叉印证，字段中 `code_status` 记为 `verified`，但证据等级整体为 `abstract_only`；建议在可访问 GitHub 的环境复核 LICENSE 与 README。
- **YouTube 视频**：R005–R010 标题与年份来自 Awesome JEPA 清单与 AI Wiki 交叉引用，播放器未直接打开；时长、订阅数、字幕与播放量均未采集，未编造。
- **B 站视频**：R026–R031 标题、发布日期与内容说明来自搜索摘要；UP 主账号名、时长、弹幕与字幕状态未核验，证据等级 `abstract_only`。
- **R003 V-JEPA 2 官方博客**：页面返回登录墙（`Not Logged In`），标题与基准信息以 arXiv:2506.09985 与官方仓库为准，标记 `inaccessible`。
- **R016 Substack 文章**：站点不被抓取，正文深度、是否含代码未核验。
- **论文编号待补**：R030 Human-JEPA、R034 虎嗅报道对象、R036 反事实世界模型对应论文的 arXiv 编号在检索摘要中缺失，需二次检索补录到 `paper_url`。
- **许可说明**：I-JEPA / V-JEPA 为 CC BY-NC 4.0（非商业）；V-JEPA 2 代码以 MIT 为主、部分工具文件 Apache-2.0；LeJEPA、LeWM 许可证以仓库内 LICENSE 为准，本次汇总来自第三方模型卡说明。
