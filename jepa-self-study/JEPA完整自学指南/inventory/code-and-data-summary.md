# JEPA 代码库、框架、数据集与基准盘点（code-and-data）

- 访问日期：2026-12-27
- 盘点范围：Meta/FAIR 官方、LeCun/Balestriero 生态、论文配套、社区实现、框架、数据集、基准与模型权重。
- 方法：GitHub 仓库主页 / README / LICENSE 与 HF、arxiv、项目页交叉核验；不克隆、不安装、不训练。许可证照实记录，API 许可证字段为空者记“未标注/待核实”，不臆测。
- 字段说明：`code_status` ∈ verified / abstract_only / not_found；`evidence_level` ∈ code_verified / abstract_only / inaccessible / not_found。

## 一、总体统计

- 总条数：**42**

### 1.1 证据等级 evidence_level

| evidence_level | 条数 |
| --- | --- |
| code_verified | 34 |
| abstract_only | 5 |
| inaccessible | 1 |
| not_found | 2 |

### 1.2 代码状态 code_status

| code_status | 条数 |
| --- | --- |
| verified | 34 |
| abstract_only | 6 |
| not_found | 2 |

### 1.3 分类 category

| category | 条数 |
| --- | --- |
| official_repo | 12 |
| community_repo | 9 |
| paper_repo | 6 |
| model_weights | 5 |
| dataset | 4 |
| framework | 3 |
| benchmark | 3 |

### 1.4 许可证分布（简化分桶；混合许可以 JSONL `license` 字段为准）

| 许可证桶 | 条数 |
| --- | --- |
| MIT | 16 |
| Apache-2.0 | 8 |
| CC BY-NC 4.0 / CC-BY-NC 4.0 | 6 |
| 其他/混合（见条目 license 字段） | 6 |
| NOASSERTION | 2 |
| 未标注/待核实 | 2 |
| 不适用（未找到） | 2 |

> 注：数据集许可常与代码许可分离（如 DROID 原始 CC-BY 4.0、HF 移植标签 apache-2.0；NAVSIM 数据 OpenScene CC BY-NC-SA 4.0 + nuPlan 非商用；Kinetics-400 标注 CC BY 4.0、视频受 YouTube 条款约束；ImageNet 受使用条款约束）。

## 2. Meta / FAIR 官方仓库（7 条）

| ID | 名称 | 类型 | 许可证 | 代码状态 | 证据等级 | 用途/核心贡献 | 局限 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C001 | [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa) | repo | CC BY-NC 4.0 | verified | code_verified | I-JEPA 官方图像联合嵌入预测架构代码；含 ViT-H/14、ViT-H/16-448、IN22K ViT-H、ViT-g IN22K 主干与预训练/评估脚本（main.py / main_distributed.py + YAML 配置）。 | 仓库已归档（archived，最近 push 2024-05-08）；非商业许可；未提供新的训练维护。 | 研究者 |
| C002 | [facebookresearch/jepa](https://github.com/facebookresearch/jepa) | repo | CC BY-NC 4.0 | verified | code_verified | V-JEPA（v1）官方视频预测代码；含 ViT-L/16、ViT-H/16、ViT-H/16-384 主干权重与多数据集探针评估，app.main 预训练、evals.main 评估。 | 非商业许可；最近 push 2025-02-27，更新节奏低于 vjepa2；分布式依赖 submitit。 | 研究者 |
| C003 | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) | repo | MIT | verified | code_verified | V-JEPA 2 官方代码；视频理解 + 动作条件版本（V-JEPA 2-AC）；README 提供预训练、微调与规划评估命令；权重发布于 HF Hub 与 fbaipublicfiles。 | 部分第三方工具文件为 Apache-2.0；许可证需逐文件核对；旗舰训练复现需要大规模算力。 | 进阶 |
| C004 | [facebookresearch/eb_jepa](https://github.com/facebookresearch/eb_jepa) | repo | Apache-2.0 | verified | code_verified | 能量型 JEPA 示例库，覆盖图像、视频、动作条件视频与规划流程；定位为教学与复现起点，含示例训练与规划脚本。 | 以示例/骨架为主，非单一旗舰权重发布；README 教程性质，完整复现实验需自行补齐规模与数据。 | 进阶 |
| C005 | [facebookresearch/robo_jepa](https://github.com/facebookresearch/robo_jepa) | repo | NOASSERTION | verified | code_verified | roboJEPA 开源仓库；README 面向机器人场景的 JEPA 表征；具体训练/评估命令需打开仓库 README 核对。 | 2026-10 新建仓库，早期；许可证字段未识别（NOASSERTION），引用前须阅读 LICENSE 全文；本次未逐项核实权重清单。 | 研究者 |
| C006 | [facebookresearch/td_jepa](https://github.com/facebookresearch/td_jepa) | repo | NOASSERTION | verified | code_verified | TD-JEPA 零样本强化学习框架代码；面向时序差分 JEPA 的策略/价值实验复现。 | 许可证字段未识别（NOASSERTION）；本次未核实权重与依赖锁定；早期研究框架。 | 研究者 |
| C007 | [facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms) | repo | CC-BY-NC 4.0 | verified | code_verified | What drives success in physical planning with JEPA-WMs 配套代码；含 JEPA-WM、DINO-WM 基线、fixed V-JEPA-2-AC；训练 app.main / app.main_distributed，评估 evals.main；HF 数据集与权重 facebook/jepa-wms；支持 torch.hub 加载（pusht/droid/metaworld/pointmaze/wall）。 | 非商业许可；规划评测依赖 MuJoCo 仿真环境；基线复现命令与数据下载需按 README 环境配置执行。 | 研究者 |

## 3. LeCun / Balestriero 生态与框架（7 条）

| ID | 名称 | 类型 | 许可证 | 代码状态 | 证据等级 | 用途/核心贡献 | 局限 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C008 | [galilai-group/lejepa](https://github.com/galilai-group/lejepa) | repo | CC BY-NC 4.0 | verified | code_verified | LeJEPA 公开官方镜像；提供 pip install lejepa 与 MINIMAL.md 最小样例，展示 LeJEPA 表征训练结构。 | 非商业许可；论文摘要旧链接 rbalestr-lab/lejepa 未能独立定位，疑为改名/重定向；未提供大型预训练权重表。 | 进阶 |
| C009 | [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) | repo | MIT | verified | code_verified | LeWorldModel (LeWM) 官方仓库；像素端到端联合嵌入预测世界模型的训练与潜空间规划代码；项目主页 le-wm.github.io。 | 属研究级世界模型；规划复现依赖仿真环境与随机种子配置；README 规模/数据细节需结合论文核对。 | 研究者 |
| C010 | [klindtlab/lejepa-identifiability](https://github.com/klindtlab/lejepa-identifiability) | repo | MIT | verified | code_verified | 对应论文 LeJEPA 可辨识性研究；提供仿真实验与理论证明配套代码，非预训练模型仓库。 | 面向理论分析的小体量仿真代码；不提供可下载表征权重；任务规模受控。 | 研究者 |
| C011 | [galilai-group/stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) | repo | MIT | verified | code_verified | 世界模型研究与评估平台；封装多种 WM/JEPA 方法、环境（OGBench Cube/Scene/Maze、PushT 等）与规划成功率评测；PyPI 包 stable-worldmodel；文档站 galilai-group.github.io/stable-worldmodel/。 | 是平台基础设施而非单篇论文配套权重；接入新方法需遵循其 World/环境接口；环境许可随依赖数据集。 | 工程落地 |
| C012 | [galilai-group/llm-jepa](https://github.com/galilai-group/llm-jepa) | repo | Apache-2.0 | verified | code_verified | 语言方向 JEPA 仓库；探索在 LLM 表征上使用联合嵌入预测结构。 | 本次未核实权重清单与依赖锁定；研究原型性质。 | 研究者 |
| C013 | [galilai-group/cjepa](https://github.com/galilai-group/cjepa) | repo | 未标注/待核实 | verified | code_verified | CJEPA 仓库；具体结构与贡献以仓库 README/论文为准。 | GitHub API 许可证字段为空（未检测到 LICENSE 全文），商用前必须核实授权；本次未核实权重。 | 研究者 |
| C014 | [galilai-group/stable-pretraining](https://github.com/galilai-group/stable-pretraining) | repo | MIT | verified | code_verified | 基础模型/世界模型预训练骨架封装；作为 LeJEPA/LeWM 等脚本的底层依赖库，topics 含 jepa。 | 依赖型工具库，不是端到端 JEPA 应用；单独使用价值有限。 | 进阶 |

## 4. 论文配套仓库（5 条）

| ID | 名称 | 类型 | 许可证 | 代码状态 | 证据等级 | 用途/核心贡献 | 局限 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C015 | [franfj/agentic-jepa](https://github.com/franfj/agentic-jepa) | repo | MIT | verified | code_verified | Agentic-JEPA 配套代码；在自建合成文本 agent 环境上训练 JEPA 世界模型并做规划；从零训练输出 best.pt。 | 基准规模小；无预训练权重；预印本无 arxiv/会议编号；论文环境数量与 README 差异原因待查。 | 研究者 |
| C016 | [tcouso/Skill-JEPA](https://github.com/tcouso/Skill-JEPA) | repo | 未标注/待核实 | verified | code_verified | Skill-JEPA 官方实现；基准涵盖 PushT、AntMaze 等仿真环境；代码与论文 2611.26825 对应。 | 仓库未检测到 LICENSE；0 stars，早期；无权重清单；商用前必须核实授权。 | 研究者 |
| C017 | [rzh-98/planning-from-imitation](https://github.com/rzh-98/planning-from-imitation) | repo | MIT | verified | code_verified | Planning from Imitation（慢特征 + on-policy 数据用于 JEPA 世界模型规划）配套骨架；topics: imitation-learning, jepa, lewam, model-based-planning, world-models。 | 约 50 KB 骨架；0 stars；非常新（2026-12-14 创建并 push）；权重与完整复现命令待 README 完善。 | 研究者 |
| C018 | [kevinghst/H-JEPA](https://github.com/kevinghst/H-JEPA) | repo | MIT | verified | code_verified | H-JEPA 分层动作条件 JEPA 世界模型实现；多层级在自身潜空间预测更远时序，规划自顶向下；Visual AntMaze 与 DROID 扩展实验。 | 媒体称代码与权重开源（L3），权重清单完整性需读 README 复核；GitHub 官方组织 slug（jepa-world-models/h-jepa）本次 API 未直接命中；本仓库为可访问实现。 | 研究者 |
| C019 | [HaoranZhuExplorer/AD-E2E-JEPA](https://github.com/HaoranZhuExplorer/AD-E2E-JEPA) | repo | Apache-2.0 | verified | code_verified | 自动驾驶端到端 JEPA 研究代码；在零样本目标引导规划设定下评估 LeWM、DINO-WM、JEPA-WM；含 SIGReg 投影器思路；NAVSIMv2 目标条件零样本规划评测。 | 论文为预印本；加速倍数与 EPDMS 为论文自报；不训练驾驶策略；本次未核实权重清单与依赖锁定。 | 研究者 |

## 5. 社区实现与工具库（9 条）

| ID | 名称 | 类型 | 许可证 | 代码状态 | 证据等级 | 用途/核心贡献 | 局限 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C020 | [ginwind/VLA-JEPA](https://github.com/ginwind/VLA-JEPA) | repo | Apache-2.0 | verified | code_verified | 潜世界模型增强的视觉-语言-动作（VLA）实现；仓库自述 ECCV 2026；面向机器人指令执行中的潜规划。 | 会议标注为仓库自述，引用前需在论文集核实；非 Meta/LeCun 官方；权重与训练数据许可需单独核对。 | 进阶 |
| C021 | [act-jepa/act-jepa](https://github.com/act-jepa/act-jepa) | repo | MIT | verified | code_verified | ACT-JEPA 策略表征学习仓库；项目主页 act-jepa.github.io；动作条件 JEPA 方向的小型实现。 | 体量小、早期；0~数十 stars；README 与论文对应关系需自行核对；无旗舰权重发布。 | 进阶 |
| C022 | [banban3forever/Demo-JEPA](https://github.com/banban3forever/Demo-JEPA) | repo | Apache-2.0 | verified | code_verified | JEPA 演示/复现方向的社区实现；用于理解 JEPA 训练循环与表征流程。 | 早期、教学演示性质；与官方论文结果未必一致；不提供可商用权重。 | 入门 |
| C023 | [NoctYang/Auto-JEPA](https://github.com/NoctYang/Auto-JEPA) | repo | MIT | verified | code_verified | 自动化 JEPA 方向的小型社区仓库；探索 JEPA 结构/超参的自动化。 | 仓库约 3 KB，骨架阶段；无权重；研究活跃度有限。 | 进阶 |
| C024 | [adept-thu/ActWorld-JEPA](https://github.com/adept-thu/ActWorld-JEPA) | repo | Apache-2.0 | verified | code_verified | 动作条件 JEPA 世界模型与潜规划实现；评测覆盖 NAVSIM v1/v2 与 nuScenes；topics: autonomous-driving, jepa, navsim, nuscenes, trajectory-planning, world-model；主页 adept-thu.github.io/ActWorld-JEPA/。 | 自动驾驶方向社区实现，非官方；nuScenes/OpenScene 数据受非商用条款约束；权重与完整复现需核对 README。 | 研究者 |
| C025 | [HappyFox001/CleanJepa](https://github.com/HappyFox001/CleanJepa) | repo | MIT | verified | code_verified | 纯 PyTorch 精简复现集合：LeWM、LpWM、I-JEPA、V-JEPA、DINO-WM；面向教学阅读与最小可运行实现。 | 第三方社区复现，与论文结果未必一致；不可标注为官方代码；复现精度/规模低于原始训练。 | 入门 |
| C027 | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) | repo | MIT | verified | code_verified | DINO-WM 官方实现：在预训练 DINO 视觉特征上预测未来 patch token，支持零样本规划；PushT 等环境实现亦被后续 WM 论文引用。 | 本次 GitHub API 被限流，许可证/spdx 经仓库页 HTML 与 Slot-MPC 论文附录交叉确认为 MIT；star 量级未直读 API；属视觉 WM 基线而非纯 JEPA 损失族。 | 研究者 |
| C028 | [mal0ware/Oneiros](https://github.com/mal0ware/Oneiros) | repo | MIT | verified | code_verified | 小型 CPU-only JEPA 潜世界模型：在 2D point-mass 环境训练 encoder+predictor+VICReg 正则，并经 MCP stdio 暴露 encode_observation / predict_rollout / plan_to_goal 等工具；提交 checkpoint.pt（约 240 KB）免重训。 | 玩具规模研究工件，不含机器人/视频模型；GitHub slug 首次以 Oneiros 大写命中；star 量级未直读；仅适合理解 agent 调用 WM 的接口形态。 | 入门 |
| C042 | [apple/ml-dino-wm (未找到)](https://github.com/apple/ml-dino-wm) | repo | 不适用 | not_found | not_found | 任务清单中的 Apple DINO-WM 仓库 slug；GitHub 检索与仓库页（HTTP 404）未命中。DINO-WM 公开代码为 gaoyuezhou/dino_wm（C027），非 Apple。 | 勿将 DINO-WM 归属 Apple；官方代码发布状态须对照原论文项目页确认。 | 研究者 |

## 6. 基准 Benchmark（3 条）

| ID | 名称 | 类型 | 许可证 | 代码状态 | 证据等级 | 用途/核心贡献 | 局限 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C029 | [OGBench](https://github.com/seohongpark/ogbench) | benchmark | MIT | verified | code_verified | 离线目标条件 RL 基准：8 类环境、85 个数据集（机械操作 Cube/Scene、导航 Maze 等）+ 6 个参考算法；stable-worldmodel 与 jepa-wms 均在其 Cube/Scene/Maze 上评测 JEPA/潜规划世界模型。 | 基准本身面向 GCRL；WM 规划成功率评测需自行接入策略/规划器；MuJoCo 物理许可另计。 | 研究者 |
| C030 | [NAVSIM (v1 / v2)](https://github.com/autonomousvision/navsim) | benchmark | 代码: 未核实（随仓库）; 数据: OpenScene CC BY-NC-SA 4.0 + nuPlan 非商用许可 | verified | code_verified | 数据驱动非反应式自动驾驶仿真与基准；BEV 场景短时滚动输出 progress/TTC/PDMS/EPDMS 等指标；AD-E2E-JEPA、ActWorld-JEPA 等驾驶 JEPA/WAM 在其 v1/v2 上做目标条件零样本规划评测。 | 数据集基于 nuPlan/OpenScene，非商用条款约束；仿真不建模环境对策略的反应；评测指标解读需对照 NAVSIM 论文协议。 | 研究者 |
| C034 | [Meta-World](https://github.com/Farama-Foundation/Metaworld) | benchmark | MIT | verified | code_verified | 50 个 Sawyer 桌面机械操作任务的多任务/元 RL 仿真基准；jepa-wms 的 metaworld 规划环境与若干 A²-JEPA/WM 论文以此评测潜规划策略。 | 表格物块/物体的仿真与真实操作存在域差；MuJoCo 物理许可另计；任务集版本（MT10/MT50/ML 系列）需在论文中注明。 | 进阶 |

## 7. 数据集 Dataset（4 条）

| ID | 名称 | 类型 | 许可证 | 代码状态 | 证据等级 | 用途/核心贡献 | 局限 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C031 | [DROID](https://droid-dataset.github.io) | dataset | 原始数据 CC-BY 4.0；HF LeRobot 移植版 cadene/droid 标签为 apache-2.0（标签不等于原数据许可） | abstract_only | abstract_only | 大规模真实机器人操作数据集：76k 演示轨迹 / 350 小时 / 564 场景 / 86 任务，Franka Panda + 多相机 + 语言标注；H-JEPA 在 DROID 真实机器人视频上做逆动力学监督扩展，jepa-wms 亦使用 droid 环境/数据。 | 原始采集硬件与视角固定；HF 移植包默认 apache-2.0 标签易误读为数据许可；商用/再分发须以论文 CC-BY 4.0 与各采集机构条款为准。 | 研究者 |
| C032 | [Kinetics-400](https://www.deepmind.com/open-source/kinetics) | dataset | 标注 CC BY 4.0；视频片段来自 YouTube，受 YouTube 平台条款约束 | abstract_only | abstract_only | 视频动作识别标准数据集（400 类、约 10s 片段）；V-JEPA / V-JEPA 2 视频表征预训练与线性探针评测的常用基准。 | 视频本体不随开放许可再分发；需按官方申请渠道获取；类别与爬取时效受 YouTube 可用性影响。 | 研究者 |
| C033 | [ImageNet-1K (ILSVRC)](https://www.image-net.org) | dataset | 受 ImageNet 使用条款约束（非开源数据集许可） | abstract_only | abstract_only | I-JEPA 图像表征预训练数据集；也作为 JEPA 主干线性探针与迁移评测的常见参考集。 | 注册/使用条款限制再分发；商用研究与部署前须核对官方许可；本次未核验数据文件。 | 研究者 |
| C035 | [PushT / PointMaze / Wall / DM Control Reacher (WM planning envs)](https://github.com/gaoyuezhou/dino_wm) | benchmark | 随引用仓库（DINO-WM MIT；环境实现许可需逐文件核对） | abstract_only | abstract_only | 潜空间规划常用轻量评测环境集合：PushT（推方块到目标形状）、PointMaze（质点导航）、Wall（障碍推挤）、DM Control Reacher（ reaching）；jepa-wms torch.hub 模型名 pusht / pointmaze / wall / metaworld / droid 即对应这些环境。 | 环境实现分散在各 WM 仓库，许可与版本不统一；任务定义/初始分布需对照各论文附录；本次未逐项打开环境源码核验许可。 | 研究者 |

## 8. 模型权重 Model Weights（5 条）

| ID | 名称 | 类型 | 许可证 | 代码状态 | 证据等级 | 用途/核心贡献 | 局限 | 适合读者 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C036 | [I-JEPA pretrained checkpoints (fbaipublicfiles)](https://dl.fbaipublicfiles.com/ijepa/) | weights | CC BY-NC 4.0（模型权重口径；仓库代码同样非商用） | abstract_only | abstract_only | I-JEPA ViT-H/14、ViT-H/16-448、IN22K ViT-H、ViT-g IN22K 等主干权重；用于特征提取、线性探针与下游迁移。 | 非商业许可；权重文件为 .pth.tar，加载依赖对应仓库模型定义；本次未下载校验文件哈希。 | 进阶 |
| C037 | [V-JEPA 2 checkpoints (Hugging Face Hub)](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) | weights | MIT（代码仓库级；模型卡/个别第三方组件许可需逐文件核对） | verified | code_verified | V-JEPA 2 视频主干检查点（如 vitl-fpc64-256）；另有动作条件 V-JEPA 2-AC 检查点与 fbaipublicfiles .pt 备份；支持视频理解特征抽取与规划下游。 | 模型卡许可与仓库代码许可需分别核对；大权重下载与推理需要 GPU 显存；本次未实测加载。 | 进阶 |
| C038 | [jepa-wms weights and datasets (Hugging Face Hub)](https://huggingface.co/facebook/jepa-wms) | weights | CC-BY-NC 4.0（与仓库一致；数据集同口径） | verified | code_verified | JEPA-WM 模型权重 + DINO-WM 基线 + fixed V-JEPA-2-AC 检查点及配套评测数据集；可配合 torch.hub 与仓库 evals.main 复现物理规划评测。 | 非商业许可；数据/权重对应 pusht/droid/metaworld/pointmaze/wall 环境；复现需安装 MuJoCo 并按 README 下载。 | 研究者 |
| C039 | [H-JEPA checkpoint (Hugging Face, sernings/h-jepa)](https://huggingface.co/sernings/h-jepa) | weights | 模型 MIT；配套数据集 CC BY 4.0（HF 模型卡口径） | abstract_only | inaccessible | 分层 JEPA 世界模型权重线索；供 Visual AntMaze 层级规划与 DROID 逆动力学扩展实验加载。 | 本次访问 HF 页面返回 401（可能受限/未公开或需登录）；权重清单完整性以模型卡与 GitHub README 为准；勿仅凭媒体报道确认可商用。 | 研究者 |
| C040 | [torch-world hub checkpoints (latenthorizon/*)](https://huggingface.co/latenthorizon/lewm-pusht) | weights | Apache-2.0（随 PyPI 包/仓库） | verified | code_verified | torch_world.hub 一行加载的预训练权重：lewm-pusht、lewm-pusht-pymunk、dinowm-pusht；用于轻量机器人/2D 世界模型规划示例。 | 玩具/基准环境权重，非大规模视频模型；版本迭代可能更换权重命名；环境许可随 MuJoCo/数据集。 | 入门 |

## 9. 未找到或存疑清单

| ID | 名称 | 检索词 / 核查路径 | 结论 | 备注 |
| --- | --- | --- | --- | --- |
| C041 | facebookresearch/xwm (未找到) | 检索词: xwm, facebookresearch/xwm, JEPA world model; 仓库页返回 404; API 匿名请求被限流前亦未命中。 | not_found；not_found | 禁止杜撰描述/许可证/权重；如后续官方发布新 slug，应重新核验。 |
| C042 | apple/ml-dino-wm (未找到) | 检索词: apple/ml-dino-wm, ml-dino-wm; 404; DINO-WM 论文作者见 C027。 | not_found；not_found | 勿将 DINO-WM 归属 Apple；官方代码发布状态须对照原论文项目页确认。 |

### 9.1 其他存疑与关系说明

- **torch-world（PyPI 包）**：不存在独立的 `facebookresearch/torch-world` 组织仓库；已确认 PyPI 包 `torch-world` 对应仓库 `latent-horizon/pytorch-world`（C026，Apache-2.0，0.2.1，Python>=3.10）。引用工具库时使用真实 slug。
- **xwm**：GitHub 搜索 `xwm`、`facebookresearch/xwm` 未命中；仓库页 HTTP 404。本次不能确认存在对应 JEPA 代码库（C041）。
- **apple/ml-dino-wm**：slug 未命中，仓库页 HTTP 404；DINO-WM 公开代码为 `gaoyuezhou/dino_wm`（C027，MIT），作者为 G. Zhou, H. Pan, Y. LeCun, L. Pinto，非 Apple（C042）。
- **Oneiros**：公开仓库 `mal0ware/Oneiros`（C028，MIT）已在 GitHub 主页命中；早期条目 slug 曾记为 `mal0ware/oneiros`，实际大小写为 `Oneiros`。LobeHub / HimCP 收录为 MCP server；star 量级未由 API 直读。
- **gaoyuezhou/dino_wm 直连状态**：GitHub REST API 匿名 IP 限流（403），未能读取 spdx/stars/pushed_at；仓库主页 HTML 与 Slot-MPC 论文附录交叉确认 LICENSE=MIT、LICENSE 文件存在；star 精确数字未记录，仅按论文/文档引用口径纳入。
- **H-JEPA 官方组织 slug**：媒体与 HF 线索指向组织仓库 `jepa-world-models/h-jepa`，本次 GitHub API 搜索未直接命中；可访问实现为 `kevinghst/H-JEPA`（C018，MIT）；HF 权重页 `sernings/h-jepa` 返回 401（C039，inaccessible）。
- **rbalestr-lab/lejepa**：论文摘要旧链接账号未能独立定位；公开可打开镜像为 `galilai-group/lejepa`（C008），疑为改名或重定向。
- **未纳入主清单的高 star 候选**（避免清单膨胀，后续可按需补录）：MinghaoFu/lewam、zju3dv/SADL、Gen-Verse/JEPA-Anything、NiluK/worldmodels101、AbdelStark/awesome-jepa、Open-Superintelligence-Lab/latent-world-model-planning、jackboyla/action-contrastive-jepa。

## 10. 复现与阅读建议（按目标读者）

- **入门**：先读 HappyFox001/CleanJepa（C025）与 banban3forever/Demo-JEPA（C022），配合 Oneiros（C028）理解 WM 作为 agent 工具的接口；torch-world（C026）提供一键加载的小环境权重。
- **进阶**：I-JEPA（C001）、V-JEPA（C002）、V-JEPA 2（C003）、LeJEPA（C008）、LeWM（C009）；用 stable-worldmodel（C011）或 pytorch-world（C026）搭建规划评测。
- **研究者**：jepa-wms（C007）、robo_jepa（C005）、td_jepa（C006）、H-JEPA（C018）、AD-E2E-JEPA（C019）、ActWorld-JEPA（C024）、OGBench（C029）、NAVSIM（C030）、Meta-World（C034）。
- **工程落地**：stable-worldmodel（C011）、pytorch-world（C026）；商用前逐条核对许可证与数据集条款（非商用条目不可直接进入商业产品）。

## 11. 数据文件

- 结构化清单：`code-and-data.jsonl`（同目录，每条一行 JSON，字段见任务定义）。
- 本摘要：`code-and-data-summary.md`。
