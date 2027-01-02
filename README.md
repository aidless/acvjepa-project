# AC-VJEPA: From "Is LLM a dead end?" to a runnable action-conditioned world-model stack

[![CI](https://github.com/aidless/acvjepa-project/actions/workflows/failpoint-chaos-ci.yml/badge.svg)](https://github.com/aidless/acvjepa-project/actions/workflows/failpoint-chaos-ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)  [![Data](https://img.shields.io/badge/data-CC--BY--4.0-lightgrey.svg)](LICENSE-DATA)

> **English TL;DR**: A two-phase project responding to LeCun's 'LLM is a dead end' critique: it first converts the route dispute into falsifiable claims, then builds a runnable action-conditioned V-JEPA reference implementation with DDP training, chaos drills, monitoring, data assembly, and a preregistered M3 evaluation. Verify offline with `./verify_all.ps1` (59/59 checks); official weights are downloaded separately under Meta's terms. It is an offline research artifact — no robot control or live network effects.

围绕 Yann LeCun 对「大语言模型是死胡同」这一批评展开的**研究 + 工程**双阶段项目：先把路线之争转化为可证伪命题，再把它落成一套可运行的 **动作条件 V-JEPA（AC-VJEPA）** 工程体系——训练、分布式、混沌工程、监控、数据装配与评测预注册俱全。

- **许可证**：MIT（见 `LICENSE`）。官方 V-JEPA 2 权重不随仓库分发，需自行从 Hugging Face 下载并遵守 Meta 条款（见下文「权重」）。
- **验证基线**：59/59 全绿，`.\verify_all.ps1` 一键可重跑（见 `VERIFY_RESULTS.md`）。
- **语言**：工程手册与研究报告以中文为主，代码/docstring 英文。

## 项目是什么

1. **阶段一 · 研究与评估（2026-08-14）**：事实核验「LeCun 批评 LLM / JEPA 路线 / AMI Labs」叙事，产出审慎评估报告、11 页 PPT 与多份深度报告。核心结论：LeCun 的问题诊断（纯语言缩放不足以解决具身自主性）成立，但「LLM 是死胡同」的绝对化结论超出证据；更可能是 LLM × JEPA 混合智能体。评估报告由 Manus AI 生成（见 `LICENSE` 第三方说明）。
2. **阶段二 · AC-VJEPA 工程实现（2026-08-15 起）**：可运行的 Python 参考实现 + 混沌工程/弹性恢复/监控/CI 体系：动作条件 V-JEPA 训练核心、DDP 多机训练、2:1 异构微批、UpdatePlan 拓扑感知、混合精度弹性恢复、数据游标账本、三层 KV checkpoint 缓存、防篡改 HITL 账本、Prometheus/Grafana 监控、Rendezvous—GitOps 并发仲裁、本地/K8s 混沌演练与 CI 门禁；以及官方 V-JEPA 2.1 权重适配、M2 数据装配（RoboCasa 适配器 / B 层视频切窗 / 端到端装配）、P1/P2 训练入口与 M3 评测预注册。

## 文档分区（核心裁决科学 vs 继承工程基建）

本仓库服务**双目标**，文档相应分两区，阅读时请注意区分：

- **核心裁决科学**（服务「路线之争可证伪裁决」）：`PROJECT_PLAN.md`、`HYPOTHESES.md`、`BLUEPRINT.md`、`M3_MPC_EVALUATION_DESIGN.md`、`DATA_MANIFEST.md`、`实验记录与负结果报告_2026-08-17.md`、`M2_M3_REAL_RUNBOOK.md`、`现状评审_2026-08-17.md`、`H-M1_主动外联包_2026-08-17.md`、`最小真实数据集方案_2026-08-17.md`、`WAM生态学习报告_2026-08-15.md`、`C9_*.md`、`jepa_agent_project_findings.md`、`m3_mpc_eval.py` / `scripts/` 评测链、`experiments/`。
- **继承工程基建**（阶段二工程实现，服务「可运行 AC-VJEPA 体系」）：DDP / 混沌工程 / 弹性恢复 / 监控 / HITL 账本 / K8s / GitOps 仲裁等约 70 篇运维手册与对应模块（`ac_vjepa_core.py`、`heterogeneous_microbatch_*`、`checkpoint_cache_*`、`monitoring/`、`k8s/` 等）。
- **JEPA 自学与 atb（2026-12-29 接入）**：`jepa-self-study/` —— JEPA 完整自学指南、深度研究二～五（含 TTT/OOD、表征学习版 TTT 的 P10–P10g 诊断）、`agent-transition-bench`（NumPy 离线评测包，154 tests OK，证据台账 95/95）与 owner 状态/交接摘要；全部为合成玩具协议，详见其 README。

> 现状评审（2026-08-17）：工程基建完成度极高，但核心裁决目标仍卡在真实数据——详见 `现状评审_2026-08-17.md`。

## 本项目证明什么 / 不证明什么

**已证明（可复现的本地证据）**：

- **工程链路是通的**：`verify_all.ps1` 给出 59/59 全绿（Windows 11 + Python 3.12.7 + torch 2.5.1+cu121 沙箱，含 5 组单元测试、22 项独立冒烟、6 项配置校验、Gloo 双进程语义回归 4/4、容器与契约 3/3）。本机（Linux + CPU）复核：`python -m unittest discover -s . -p "test_*.py"` → **15 tests OK**，`ac_vjepa_core.py` 冒烟通过（training_loss 1.454，fallback_mode=llm_supervision 按设计回退）。
- **三条预注册假设已被裁决（且都为 refuted）**，每条都修正了一条技术判断：
  - H-T2 投影头容量：**refuted（方向反转）**——32–64 头非瓶颈、加宽反而变差（w32=-3.505 / w64=-3.300 / w128=-2.719 / w256=-1.732，比率 4.80）；
  - H-T4 EMA 无收益：**refuted**——同步目标（硬拷贝）训练崩溃，EMA 是**必要**配置（|Δ|=1715%）；
  - H-D1 失败轨迹价值：**refuted（合成链路级，地板效应）**——全成功 0.05 vs 失败注入 0.05，p=1.0。
  - 详见 `实验记录与负结果报告_2026-08-17.md`；负结果被如实记录并明确标注局限。
- **控制权分层与运行时边界**：AC-VJEPA 不生成电机电流/关节力矩，只在受限动作块上预测短期潜在后果并影响候选排序；LLM 不在运动控制关键路径内（见 `Action-conditioned V-JEPA 双臂部署：运行时边界.md`）。

**不证明（明确未达成 / 超出范围）**：

- **任何路线判定（H1/H0、X/Y/Z）**：核心裁决目标仍卡在**真实数据**——`现状评审` 明确「工程基建完成度极高，但核心裁决目标仍卡在真实数据」；所有已执行实验均为**合成/链路级证据**，明确标注「不进入任何路线判定」。
- **任何真实世界模型性能**：合成数据（纯随机张量/结构化合成帧）、ImageReach/2D 环境、演示级训练规模（20 epochs）、粗放评分函数——三者共同限制，**不能**解释为对假设的一般性否定。
- **任何真实机器人控制**：仓库是离线研究与参考实现，不含真实网络扰动、机器人控制、云端操作命令（执行器属受控基础设施职责）。
- **任何生产部署**：无真实集群/多卡 NCCL 长时间运行记录；DDP 回归为 Gloo 双进程语义级（非 NCCL 硬件/网络行为）。
- **任何「LLM 是死胡同」的绝对化结论**：阶段一评估结论是「LeCun 问题诊断成立，但绝对化结论超出证据」——更可能是 LLM × JEPA 混合智能体。

## 快速上手

```powershell
# 0) 依赖
python -m pip install -r requirements.txt

# 1) 全部离线验证（幂等；结果写入 verify_artifacts/ 与 VERIFY_RESULTS.md）
.\verify_all.ps1

# 2) 单个模块冒烟
python ac_vjepa_core.py                                   # 训练步 + EMA + 安全回退状态机
python heterogeneous_microbatch_chaos_framework.py        # 5 类 2:1 故障注入
python checkpoint_cache_load_shedding_simulator.py        # 高并发缓存防雪崩
python validate_monitoring_config.py                      # 18 alerts / 10 rules / 19 panels

# 3) 单元测试（避开损坏的 deepeval 插件，见 VERIFY_RESULTS 备注）
python -m unittest -v test_heterogeneous_microbatch_failpoints.py

# 4) Gloo CPU 双进程语义回归（Windows 需 USE_LIBUV=0；内存不足时 WinError 1455）
$env:USE_LIBUV='0'; $env:CUDA_VISIBLE_DEVICES='-1'
python make_demo_ddp_data.py --root verify_artifacts/demo_ddp_data
python scripts/manual_gloo_runner.py test_dynamic_nccl_full_state_equivalence.py
```

Quickstart 冒烟实测（2026-11-10，Linux · Python 3.12，真实输出节选）：

```text
$ python3 validate_monitoring_config.py
{"smoke_test":"passed","alerts":18,"recording_rules":10,"dashboard_panels":19}

$ python3 ac_vjepa_core.py
{'device': 'cuda', 'training_loss': 1.56018, 'normal_mode': 'normal',
 'fallback_mode': 'llm_supervision', 'latency': {'count': 2.0, 'p50_ms': 5.2504,
 'p95_ms': 7.9656, 'p99_ms': 8.2070}}
```

## 架构总览

LLM × JEPA 混合智能体的核心架构（源图 `hybrid_agent_architecture.mmd`，同内容内嵌如下）：

```mermaid
flowchart LR
    U[用户目标与约束] --> L[语言模型 理解、知识、高层分解]
    S[相机、触觉、状态传感器] --> E[感知编码器 多模态状态估计]
    E --> W[动作条件世界模型 预测后果与不确定性]
    L --> P[规划、搜索与验证器 生成并校验候选方案]
    W --> P
    P --> C[控制器 安全约束下执行]
    C --> A[现实环境]
    A --> S
    A --> R[任务结果与反馈]
    R --> L

    classDef lang fill:#0B3C5D,stroke:#0B3C5D,color:#FFFFFF;
    classDef world fill:#14B8A6,stroke:#0F766E,color:#FFFFFF;
    classDef exec fill:#F59E0B,stroke:#B45309,color:#1F2937;
    classDef env fill:#E5E7EB,stroke:#6B7280,color:#1F2937;
    class L lang;
    class E,W world;
    class P,C exec;
    class U,S,A,R env;
```

## Results（已跑实验与验证数字）

以下数字全部取自仓库内落盘证据（`VERIFY_RESULTS.md`、`experiments/`、`实验记录与负结果报告_2026-08-17.md`），无编造。

### 预注册实验（H-T2 / H-T4 / H-D1，合成数据级，均为负结果）

| 假设 | 预注册判据 | 实测 | 判定 | 证据 |
|---|---|---|---|---|
| H-T2 投影头容量 | 饱和点 <768：边际收益比 <0.2 且 d<0.2 | w32=-3.505 / w64=-3.300 / w128=-2.719 / w256=-1.732；比率 **4.80**、d=**9.9** | **refuted**（方向反转：窄头更优） | `experiments/ht2_ht4_2026-08-16/` |
| H-T4 EMA 无收益 | \|Δ\|<5% 且 CI 不含实际差异 | ema=-3.300 vs sync=0.204，\|Δ\|=**1715%** | **refuted**（EMA 收益巨大，冻结骨干配置下同步目标训练崩溃） | 同上 |
| H-D1 失败轨迹价值 | 配对 p<0.05 且 h>0.3（失败注入更优） | 全成功 0.05 vs 失败注入 0.05，p=**1.0**、h=**0.0** | **refuted**（合成链路级地板效应，两模型成功率均 5%） | `experiments/hd1_2026-08-17/` |

### 工程链路验证（2026-08-15 接管验证，全绿 59/59）

| 验证组 | 结果 | 关键数字 |
|---|---|---|
| 单元测试 | 5/5 PASS | 21 用例（含 5 故障注入场景断言） |
| 独立冒烟 | 22/22 PASS | chaos framework 5 场景/17 断言；缓存 32→1 durable 读、16 writer→1 CAS |
| 配置校验 | 6/6 PASS | 18 alerts / 10 rules / 19 panels |
| Gloo 双进程语义回归 | 4/4 PASS | 118 cross-rank + 118 reference tensor 条目等价 |
| 容器与契约 | 3/3 PASS | 3 容器 Healthy 全流程实测 |
| P1/P2 CUDA 微型训练 | PASS | 冻结骨干峰值 **510.8MB**；动作条件峰值 **567.2MB** |
| M3 评测骨架（mock 链路） | 全通 | A 0.000 / B 0.033 / C 1.000 |

完整明细见 `VERIFY_RESULTS.md`；数据装配与训练配置（600 窗口/数据集、P2 20 epochs、batch 4×4、latent 128）见 `实验记录与负结果报告_2026-08-17.md`。

## What this doesn't claim / Limits

- **离线研究工件**：不含真实网络扰动、机器人控制或云端操作；合成数据仅用于链路验证，三条预注册负结果均为**合成数据级**结论，对真实数据的迁移性未验证。
- **核心裁决目标仍卡在真实数据**（2026-08-17 现状评审）：H-D1 的地板效应说明当前评测强度不足，不构成「失败轨迹无价值」的证据。
- 官方 V-JEPA 2.1 权重不入库、不随仓库分发；`verify_all.ps1` 的权重相关组在权重缺失时 SKIP。

## 权重（A 层，官方 V-JEPA 2.1 ViT-B 80M）

仓库不包含预训练权重。按 `DATA_MANIFEST.md` 的登记：

- 来源：Hugging Face `davevanveen/vjepa2.1-vitb-fpc64-384`（Meta 官方 facebookresearch/vjepa2 的 HF 转换版，ViT-B/16，384px）；
- 下载后放到 `weights/vjepa2.1-vitb-fpc64-384/model.safetensors`（已在 `.gitignore`），SHA-256 见 `DATA_MANIFEST.md`；
- 用法：`--init-from vjepa2hf:<path>[:frozen|finetune]`（训练入口）、`vjepa_backbone_smoke.py --safetensors <path>`（加载验证）；
- **许可证**：权重遵循 Meta 原条款，与仓库 MIT 协议独立。

## 目录结构

- `.py` 模块位于根目录（模块间 `from ac_vjepa_core import ...` 交叉导入，不可拆散）；
- 手册/报告为根目录 `.md`（每个工程主题都是「手册 + 安全边界 + 资料核验摘要」三件套）；
- `monitoring/`：Prometheus 规则 + Grafana dashboard；`docker/`：Compose 用 Dockerfile/healthcheck/provisioning；
- `k8s/chaos-lab/`：隔离混沌 Job 模板（immutable digest manifest）；`.github/workflows/`：CI workflows；
- `scripts/`：离线契约、Gloo 双进程 runner、CUDA 冒烟、合成帧生成；
- `weights/`（不入库）：官方权重本地存放；
- 验证产物写入 `verify_artifacts/`（不入库）。

## 关键文档索引

| 文档 | 内容 |
|---|---|
| `PROJECT_PLAN.md` | **主计划**：从路线之争到可运行实验体系（M0–M5 里程碑与门禁） |
| `杨立昆、JEPA 与 AMI Labs：技术路线与产业叙事的审慎评估.md` | 阶段一主报告（结论先行 + 事实分级 + 参考资料） |
| `杨立昆、世界模型与 AMI Labs.pptx` / `slide_content.md` | 11 页演示文稿 |
| `JEPA 世界模型训练的最大数据与算力瓶颈.md` | 数据/算力瓶颈分析 |
| `轻量级 V-JEPA：突破数据与算力限制的技术路线与实验室实施方案.md` | P0–P4 五阶段实验路线 |
| `LLM × JEPA 世界模型混合 Agent：可实施架构蓝图.md` | 混合架构（含 .d2/.mmd 源图） |
| `AC-VJEPA 核心模块使用说明.md` / `AC-VJEPA 多机多卡并行训练与梯度同步指南.md` | 训练使用与 DDP 指南 |
| `NCCL 弹性恢复与动态 UpdatePlan 混沌工程演练手册.md` | 弹性恢复 + 混沌演练 |
| `分布式训练监控、混合精度恢复与生产演练 SOP.md` | 监控 SOP |
| `Kubernetes 生产监控阈值与 Rendezvous—GitOps 并发仲裁手册.md` | 生产仲裁 |
| `DATA_MANIFEST.md` | 四层数据金字塔清单（A 官方权重 / B 本地视频 / C RoboCasa / D 真实轨迹） |
| `M3_MPC_EVALUATION_DESIGN.md` | **M3 评测预注册（v1.2）**：P3 MPC 对比的基线/指标/统计/判定阈值 + 校准分层（H-T3）+ 失败归因（H-R1）+ 模型卡 + ECE 时间轴分解/复现判定列（v1.2 扩展） |
| `HYPOTHESES.md` | **猜想假设集**：五层 11 条细分假设（路线/技术/数据/生态/元层）+ 预注册流程 |
| `BLUEPRINT.md` | **宏大蓝图**：十年推演总纲（纯思辨，无实验）——判定网络、A/B/C 分支树、X/Y/Z 终局、时间信号、决策门 |
| `WAM生态学习报告_2026-08-15.md` | 外部生态学习（12 项仓库/论文）：VLA-JEPA/INTACT/LeWorldModel/vla-evaluation-harness/LeRobot/Seed Lottery 等 + 15 条精华模式与落地储备（A22–A25） |
| `实验记录与负结果报告_2026-08-17.md` | 三预注册实验（H-T2/H-T4/H-D1 负结果）+ 工程链路验证 + M4 前置清单 + 复现要点 |
| `现状评审_2026-08-17.md` | 现状评审报告（完成度盘点 + 问题风险 + P0/P1/P2 行动建议） |
| `H-M1_主动外联包_2026-08-17.md` | H-M1 主动外联包（协作资产/目标对象/邀约文案/执行步骤） |
| `最小真实数据集方案_2026-08-17.md` | 最小真实数据集获取方案（B 层候选数据集 + 许可核对 + 最小执行路径） |
| `CLUSTER_VALIDATION_RUNBOOK.md` | B1–B9 集群验证执行清单（前置/命令/验收） |
| `M2_M3_REAL_RUNBOOK.md` | **M2/M3 真实执行交接包**：真实数据/RoboCasa 就绪后的机械执行（阶段 0–6 + G1 条件决策草稿 + 纪律） |
| `C9_正式轮观察工作表_2026-11-15.md` | C9 正式轮机械执行模板（必收信号/H 假设更新规则/账本调权流程） |
| `决策记录.md` / `STATUS.md` / `BACKLOG.md` / `VERIFY_RESULTS.md` | 决策与未决影响 / 状态快照 / 待办分级 / 验证结果 |

## 关键代码入口

| 文件 | 用途 |
|---|---|
| `ac_vjepa_core.py` | 动作条件 V-JEPA 训练核心（EMA、损失、单飞推理、安全回退状态机） |
| `train_ac_vjepa_ddp.py` | 动作条件 DDP 训练（`--init-from vjepa2hf:` 支持官方权重） |
| `train_p1_domain_adapt.py` | P1 无动作域适配训练（冻结骨干 + 无动作/事件损失） |
| `vjepa_backbone.py` + `vjepa_backbone_smoke.py` | 官方 V-JEPA 2 权重适配器（frozen/last_k/lora/finetune）+ 冒烟 |
| `robocasa_adapter.py` / `video_to_windows.py` / `assemble_m2_dataset.py` | M2 数据装配（RoboCasa 采集 / B 层切窗 / 端到端装配） |

## 安全边界与贡献

- 本仓库是**离线研究与参考实现**：不含真实网络扰动、机器人控制、云端操作命令（执行器属受控基础设施职责）；合成数据仅用于链路验证。
- 详见 `SECURITY.md` 与 `CONTRIBUTING.md`；贡献前先读 `决策记录.md` 与 `PROJECT_PLAN.md`。

## 致谢

- 研究评估部分由 Manus AI 于 2026-08-14 生成（经权利人授权以 MIT 公开）；
- 预训练权重与原始模型归 Meta AI（facebookresearch/vjepa2，arXiv:2506.09985）。

## License

Code is MIT-licensed ([LICENSE](LICENSE)). AC-VJEPA releases the experiment records and ablation results under `experiments/` under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).

GitHub's license detector reports this repository as `NOASSERTION` because it reads
a single SPDX id per repository and this one carries two. The split is deliberate:
the code stays permissively licensed so it can be reused, and the research material
stays attributable so a citation is required.

## 验收题库与复算

`eval/cases.jsonl` 是 20 条可执行验收题，覆盖本仓七个模块/数据面的关键口径（动态梯度累积计划与 DDP 损失缩放、
checkpoint 内容寻址与契约校验、分片并行加载计划、缓存装载削峰（single-flight / negative cache / AIMD 预算）、
shadow-canary 延迟分位、恢复-发布仲裁的 epoch 状态与 generation fencing、DR 权重归一、
重试退避、以及 `experiments/` 落盘结果的解析）。大部分题目的期望值不是抄文档，而是**调用模块现算**或
**真读本仓数据文件**：

```bash
python3 eval/run_cases.py            # 20/20 cases passed
python3 eval/run_cases.py --save     # 顺带把结果写进 eval/run-report.json
python3 eval/run_cases.py --selftest # 篡改一条期望值，必须变红（证明这套题会失败）
```

**数字如何复算**：`eval/run-report.json` 里每条 case 都带 `id` / `axis` / `detail`，
把 `detail` 与 `cases.jsonl` 的 `verify` 代码一起看，就能从源码复现该数字；
`--save` 重跑一次即可重建整份报告，不需要手工抄数。

**失败归因**：`run_cases.py` 不只报通过率，失败时按 `axis` 汇总（例如
`checkpoint_cache/plan: 1 条 —— CC-03`），直接指出是哪个模块的哪个口径坏了。