#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对照 arxiv 摘要页校正 papers.jsonl 的正式标题与明显失准的贡献描述。
仅改标题/贡献/局限/备注，不改 URL、编号、证据等级。"""
import json, os

BASE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(BASE, "papers.jsonl")

# id -> (title, core_contribution, limitations or None)
FIX = {
"P002": (
 "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture（I-JEPA）",
 "图像自监督表征学习：上下文编码器+预测器+EMA 目标编码器，预测被掩块区域的潜在表征，无像素重建、无手工数据增强、无对比损失。",
 None),
"P003": (
 "Revisiting Feature Prediction for Learning Visual Representations from Video（V-JEPA）",
 "把 I-JEPA 的特征预测扩展到视频：时空掩块预测 + EMA 目标编码器，学习视频表征并迁移到动作识别、追踪等任务。",
 None),
"P004": (
 "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning",
 "用 100 万+小时互联网视频预训练动作无关 JEPA，再结合少量机器人交互数据，支持物理世界的理解、预测与规划；动作理解与人类动作预期达到强结果，并给出动作条件扩展（V-JEPA 2-AC）。",
 "不是像素生成式视频模型；自监督预训练与动作条件适配是两阶段；论文报告的成功率未经本机复现。"),
"P005": (
 "LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics",
 "给出 JEPA 的完整理论：证明各向同性高斯是嵌入应遵循的最优分布，提出 Sketched Isotropic Gaussian Regularization（SIGReg）目标，使训练可扩展、有理论依据，减少启发式技巧。",
 "理论结论依赖其假设；大规模结果仍需算力与数据；本机未训练。"),
"P007": (
 "LeWorldModel (LeWM): Stable End-to-End Joint-Embedding Predictive Architecture from Pixels",
 "首个仅用两项损失（下一嵌入预测损失 + 高斯分布正则）从像素端到端稳定训练的 JEPA 世界模型，减少对 EMA、预训练编码器或辅助监督的依赖。",
 "论文报告的控制任务结果未经本机复现；动作条件规划能力以其评测设置为限。"),
"P008": (
 "Skill-JEPA: Learning Planner-Aligned Action Spaces for World Models",
 "针对规划器从高斯采样动作、而模型只见过结构化状态依赖动作的问题，用条件 VAE 学习与规划器对齐的动作空间（技能），提升远目标规划成功率。",
 "技能空间质量依赖数据覆盖；论文结果未在本机复现。"),
"P010": (
 "JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts",
 "在测试时持续更新预训练动作条件 JEPA 世界模型的潜在动力学预测器（视觉编码器与奖励头冻结），用 dense replay 累积自监督更新，应对动力学分布偏移；规划无需目标图像或在线奖励。",
 "仅适配预测器、不更新编码器；Workshop 论文（NeurIPS 2026 WM-PAI），非主会；结果未复现。"),
"P011": (
 "One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models",
 "提出 frozen-decoder 协议，把单步误差以物理单位分解为“编码器已含部分”与“预测器新增部分”；在三个连续控制环境上证明单步预测保真度与规划性能脱节，不能仅凭单步损失选模型。",
 "结论基于其特定 JEPA 世界模型与环境；不意味着单步损失普遍无用；本机未复现。"),
"P013": (
 "Good Views Are Not Enough: Global Counterexamples for Gaussian-Regularized JEPAs",
 "证明高斯正则 JEPA 在全局最优点处，“好视图足以保证场景不变性/旋转唯一”的前提不成立：高斯边际匹配可能奖励保留独立重采样的观测变异，存在旋转轨道外的等价解；给出小规模可验证反例。",
 "理论反例在简化模型上构造；对大规模模型的影响程度需进一步验证。"),
"P014": (
 "Planning from Imitation: Slow Features and On-Policy Data for JEPA World Models",
 "在 LeWM 上比较潜在空间规划器与目标条件模仿策略：当起止点在同一条训练轨迹上时模仿常大幅优于规划器；当目标取自其他轨迹时两者在 PushT 上多数失败，揭示规划相对模仿的适用边界。",
 "结论依赖 LeWM 与四个任务的设置；“慢特征/在策略数据”为其分析视角；本机未复现。"),
"P015": (
 "Why and How Auxiliary Tasks Improve JEPA Representations",
 "理论刻画带辅助回归头与潜在动力学一致性损失联合训练的简单 JEPA 变体，证明在确定性 MDP 下存在“No Unhealthy Representation Collapse”定理：两类损失同时趋零时，动力学或辅助值不同的观测不会被映射为同一嵌入。",
 "定理限定确定性 MDP 与特定损失形式；不保证所有 JEPA 变体不坍塌。"),
"P016": (
 "H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning",
 "端到端训练动作条件 JEPA 的层级结构：每层在自己学到的潜在空间预测更远未来；规划自上而下，上层预测作为下层子目标，在时间尺度分离的数据上丢弃快速不可预测细节。",
 "层级设计与任务强相关；论文结果未在本机复现。"),
"P018": (
 "World Modeling through Spectral Alignment (SpecWM)",
 "提出 SpecWM：用目标相似度核显式指定观测间应保持的关系，训练编码器在嵌入几何中复现这些关系；不同核提供从物理状态到纯自监督时序核的不同监督，并刻画全局最优解。",
 "核的选择影响表征性质；理论最优与实际训练的差距未在本机验证。"),
"P019": (
 "Learning Commute-Time-Preserving World Models for Planning (CTWM)",
 "提出 Commute-Time-Preserving World Models：用潜在位移预测器 + log-determinant 正则，使潜在距离近似环境通勤时间（受图拉普拉斯谱嵌入启发），服务于目标导向规划。",
 "连续高维环境中图拉普拉斯不可直接实例化，方法用学习近似；结果未复现。"),
"P020": (
 "Resolving Rotational Ambiguity in JEPA World Models with Anisotropic Predictors (AP-JEPA)",
 "指出稠密预测器 + 各向同性正则会吸收任意旋转、纠缠物理因子；提出闭式各向异性预测器（AP-JEPA），损失可分解为选择子空间的旋转不变稠密项与对齐不同时间因子的交叉项，不增参数、不抬高线性预测风险。",
 "理论分析与实验限于其设定；本机未复现。"),
"P021": (
 "Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models",
 "复现 Hamiltonian JEPA 发现 PushT 上目标距离从 25 增至 50/75 步时成功率由 92% 降至 31%/17%；模拟器揭示短视野无进展、长视野误差被规划器利用两类失败；提出无需训练的长视野规划改进（短跳预测支撑长程规划）。",
 "数字为论文报告、未经本机复现；改进为 training-free 启发式，仍受模型误差上限约束。"),
"P022": (
 "Self-Supervised Latent Action-Conditioned World Modeling for Time Series (ACTS-WM)",
 "面向时间序列，指出现有 JEPA 编码器常忽略观测变化背后的因子；提出 ACTS-WM，一个自监督的潜在动作条件世界模型框架，显式建模时序转移中的潜在动作与因子。",
 "方法简称 ACTS-WM 见摘要；时序任务与视觉世界模型不同，不能直接迁移结论。"),
"P024": (
 "What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?",
 "把该类方法定义为 JEPA-WMs，系统研究架构、训练目标与规划算法如何影响物理规划成功率；在仿真与真实机器人数据上发布代码、数据与检查点，组合方案在导航与操作任务上超过 DINO-WM、V-JEPA 2-AC 基线。",
 "结论依赖其数据与评测协议；检查点许可证需单独核对；本机未复现。"),
"P025": (
 "RoboJEPA: Scaling Robotic Latent World Models",
 "基于 JEPA、在覆盖 12 个机器人本体的大规模数据集上训练的潜在世界模型；其想象误差（潜在 rollout 误差）随算力呈二阶幂律，可在拟合规模之外预测模型质量，并支持机器人规划。",
 "大规模数据与算力门槛高；论文报告的幂律与成功率未经本机复现；仓库许可证待核实。"),
"P026": (
 "TD-JEPA: Latent-predictive Representations for Zero-Shot Reinforcement Learning",
 "用时序差分（TD）学习跨策略的长期潜在动力学表征，从离线、无奖励转移中训练；测试时通过闭式线性回归恢复策略，实现零样本强化学习，突破单任务/单步/在策略数据限制。",
 "零样本 RL 设定与具体环境绑定；仓库许可证为 NOASSERTION，商用前自查；本机未复现。"),
"P027": (
 "DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning",
 "DINO-WM 基于预训练 DINOv2 空间 patch 特征建模视觉动力学，无需重建像素；支持离线轨迹训练、测试时行为优化与任务无关推理，在机器人操作上零样本规划。",
 "依赖 DINOv2 预训练特征；官方代码发布状态需对照原论文页面，社区镜像为 gaoyuezhou/dino_wm（MIT）。"),
"P028": (
 "Sub-JEPA: Subspace Gaussian Regularization for Stable End-to-End World Models",
 "指出在高维环境空间直接施加各向同性高斯先验过强（表征本就位于低维流形），提出子空间高斯正则化，在学习到的低维子空间内约束分布，缓解偏差-方差失衡导致的表征坍塌。",
 "正则子空间的学习方式与稳定性仍需更多验证；本机未复现。"),
"P017": (
 "AD-E2E-JEPA: A Joint-Embedding Predictive Architecture for End-to-End Autonomous Driving",
 None, None),
"P041": (
 "Language-Reasoning JEPA: A Latent World Model for Planning over Language",
 None, None),
"P009": (
 "LeJEPA Features Are Not Isotropic, and Should Not Be（PolarReg）",
 "证明 LeJEPA 的 SIGReg 各向同性高斯正则实际无法达成目标，提出改进正则 PolarReg（ImageNet-100 上用更少 epoch 达到同等精度）；并论证自监督编码器不应追求各向同性高斯特征，因为对齐项与 SIGReg 存在冲突。",
 "改进幅度为论文报告；结论针对 LeJEPA/SIGReg 设定，不直接否定其他正则。"),
}

rows = []
with open(P, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))

changed = 0
for r in rows:
    if r["id"] in FIX:
        title, core, lim = FIX[r["id"]]
        r["title"] = title
        if core: r["core_contribution"] = core
        if lim: r["limitations"] = lim
        note = r.get("notes","")
        tag = "标题/贡献于 2026-12-27 对照 arxiv 摘要页校正为正式标题"
        if tag not in note:
            r["notes"] = (note + "；" + tag).strip("；")
        changed += 1

with open(P, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print("changed:", changed, "total:", len(rows))
