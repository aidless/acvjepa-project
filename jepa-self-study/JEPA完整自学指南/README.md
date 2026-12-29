# Zero-to-Hero 最小 JEPA 教学实验（NumPy + PyTorch 对照）

本目录是《从零到前沿：JEPA 自学指南》配套的可运行教学实验：用**合成数据**隔离演示 JEPA 的四个核心教学点，代码面向零基础读者，关键公式旁附中文解释。

> **声明：这是合成数据上的线性/小 MLP 玩具实验，不代表 I-JEPA/V-JEPA/LeJEPA 的真实规模结果，也不证明 JEPA 对文本 Agent 有效。**

## 1. 环境与依赖

- Python 3.12，NumPy 1.26.4（已在本机验证）。
- PyTorch 对照版**不需要运行**；如需运行 `minimal_jepa_pytorch.py`：`pip install torch numpy`。
- 无其他第三方依赖；不使用 GPU。

## 2. 快速开始

```bash
cd zero-to-hero/

# 标准复现：5 个种子，400 步，结果写入 JSON
python3 minimal_jepa_numpy.py --seeds 5 --steps 400 --output jepa_toy_results.json

# 先跑小规模冒烟测试（1 种子、100 步）
python3 minimal_jepa_numpy.py --seeds 1 --steps 100 --output /tmp/smoke.json
```

本次交付的真实运行命令与产物：

```bash
python3 minimal_jepa_numpy.py --seeds 5 --steps 400 --output jepa_toy_results.json
# 完整 stdout：jepa_toy_run.log
# 结构化结果：jepa_toy_results.json
```

### 命令行参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--seeds` | 5 | 随机种子数量（从 `--seed-base` 起连续编号） |
| `--seed-base` | 11 | 首个种子编号 |
| `--steps` | 400 | 每个变体训练步数（建议 300–500） |
| `--batch` | 256 | 批次大小 |
| `--lr` | 1e-3 | Adam 学习率 |
| `--ema-tau` | 0.996 | 目标编码器 EMA 系数 τ |
| `--var-w` | 25.0 | 方差 hinge 正则权重（VICReg 默认 25） |
| `--cov-w` | 1.0 | 协方差去相关正则权重（VICReg 默认 1） |
| `--gamma` | 1.0 | 方差 hinge 阈值 γ |
| `--grad-clip` | 1.0 | 全局梯度裁剪范数 |
| `--output` | `jepa_toy_results.json` | 结果 JSON 输出路径 |

## 3. 文件清单

| 文件 | 是否运行 | 作用 |
|---|---|---|
| `minimal_jepa_numpy.py` | 是（本目录结果的唯一来源） | NumPy 手写前向/反向 + 手写 Adam；6 个变体消融；打印指标表并写 JSON |
| `jepa_toy_results.json` | — | 逐种子指标、跨种子均值/标准差、训练末尾损失 |
| `jepa_toy_run.log` | — | 本次完整标准输出（含汇总表） |
| `jepa_toy_results.md` | — | Markdown 结果报告：表格、事实/推断区分、坍塌诚实说明 |
| `minimal_jepa_pytorch.py` | 否（本机无 torch） | 与 NumPy 版结构一一对应的 PyTorch 教学对照；autograd 替代手写梯度 |
| `OUTLINE-SPEC.md` | — | 全书写作规格（上游大纲，非本实验代码） |

## 4. 实验设计速览

### 4.1 合成数据（固定种子，保证可复现）

```
s_{t+1} = tanh(A s_t + B a_t + ε),   ε ~ N(0, 0.05)      # 潜状态转移
o_t     = s_t @ W_obs + η,            η ~ N(0, 0.35)      # 高维带噪观测
```

- `s_t ∈ R⁴`（低维可预测）；`a_t` 为 4 类 one-hot；`o_t ∈ R³²`（高维含噪投影）。
- 4096 对样本；划分方式：普通 80/20 随机划分；动作留出划分（训练动作 0/1/2，测试动作 3）。

### 4.2 模型

- **编码器 E**：线性 32 → 16 + tanh，把高维观测压到低维嵌入 `z`。
- **预测器 P**：输入 `[z_t, a_t]`（16+4 维）→ ReLU 隐层 32 → 输出 16 维预测。
- **目标编码器 E_t**：结构同 E；参数由 E 的 EMA 更新（`θ_t ← τ θ_t + (1-τ) θ`），目标嵌入 `z_{t+1}=E_t(o_{t+1})` 停止梯度（stop-gradient）。
- **损失**：主损失 MSE(P(z_t, a_t), z_{t+1})；可选 VICReg 风格正则——方差 hinge（维度标准差低于 γ 惩罚）+ 协方差去相关（off-diagonal 平方和）。

### 4.3 变体消融

| 变体 | 动作 | EMA | 正则 | 划分 | 教学目的 |
|---|---|---|---|---|---|
| A | ✗ | ✗ | ✗ | 随机 | 坍塌对照基线 |
| B | ✗ | ✓ | ✗ | 随机 | 单独看 EMA 的作用 |
| C | ✓ | ✓ | ✗ | 随机 | 动作条件的收益 |
| D | ✓ | ✓ | ✓ | 随机 | 完整教学版（EMA + 正则） |
| E_C_ho | ✓ | ✓ | ✗ | 动作留出 | 未见动作的泛化边界 |
| E_D_ho | ✓ | ✓ | ✓ | 动作留出 | 正则能否补救未见动作（结果：不能） |

### 4.4 评估指标（不只看 cosine）

MSE、Cosine、方差比（预测方差/目标方差）、有效秩（participation ratio `(Σλ)²/Σλ²`）、线性探针 R²（嵌入回归真实潜状态）、hit@5（候选库检索）。指标口径详见 `jepa_toy_results.md` 第 2 节。

## 5. 四个教学点 → 对应变体与指标

1. **观测含噪、状态低维**：编码器把 32 维带噪观测压到 16 维嵌入；探针 R² 检验嵌入能否线性恢复 4 维真实潜状态。
2. **动作条件的必要性**：对比 B（无动作）与 C（有动作）的 MSE / Cosine / hit@5。
3. **坍塌与防坍塌**：对比 A / B / C / D 的方差比与有效秩；EMA 与正则沿“表示展开”方向起作用（本次未复现常数坍塌，原因见结果报告第 5 节）。
4. **多指标评估**：D 与 C 的 MSE、Cosine、探针 R²、hit@5 方向不一致，说明单一指标会误导判断。

## 6. 局限与真实 JEPA 的差距清单

本实验是教学最小模型，与论文中的 I-JEPA / V-JEPA / LeJEPA 存在以下本质差距，阅读结果时必须区分：

| 维度 | 本玩具实验 | 真实 JEPA 训练 |
|---|---|---|
| 输入数据 | 4 维合成潜状态 + 线性投影高斯噪声 | 图像块 / 视频帧 / 高维多模态信号 |
| 骨干网络 | 单层线性 + tanh | ViT / CNN / 视频 Transformer 等大规模骨干 |
| 预测目标 | 下一时刻单步嵌入 | 多块、多帧、多尺度预测；多层 predictor |
| 动作空间 | 4 类离散 one-hot | 连续控制指令、语言动作、工具调用结构 |
| 训练规模 | 4096 样本、400 步、CPU、NumPy | 大规模视频/图像数据、GPU 集群、长程训练 |
| 表示质量评测 | 合成潜状态线性探针 + 小库检索 | 下游任务 finetune / linear probe、检索、规划与控制基准 |
| 时序结构 | 长度 2 的成对样本，无 rollout | 长序列自回归展开、多步预测误差累积分析 |
| 坍塌机制 | tanh 有界激活抑制了完全坍塌；观察到部分低秩收缩 | 大模型长训练下的常数/低秩坍塌，依赖 EMA、stop-grad、正则与架构约束共同防止 |
| 适用结论 | 仅用于理解公式、数据流、损失与指标 | 不能外推为真实视觉/Agent JEPA 的性能保证 |

## 7. 可复现性与实现备注

- 所有随机量由 `numpy.random.default_rng(seed)` 生成；数据矩阵 `A / B / W_obs`、参数初始化、批次采样均走固定种子。
- NumPy 1.26.4 API 使用情况：`default_rng`、`eigvalsh`、`linalg.solve` 均为稳定 API；未使用已移除的 `np.random.RandomState` 旧接口。若在更新 NumPy 版本遇到告警，优先检查 `default_rng` 接口签名，本脚本不依赖私有行为。
- 手写 Adam 包含一阶/二阶矩估计与偏差校正；梯度按全局范数裁剪，避免个别批次梯度爆炸。
- PyTorch 版与 NumPy 版的数据生成、模型维度、损失公式、正则权重、指标口径一一对应；差异仅在求导方式（autograd vs 手写解析梯度）与优化器封装。

## 8. 调参入口（教学实验，非生产训练）

- 想强化动作条件对比：增大 `B` 矩阵幅度（`make_data` 中 `0.50`）。
- 想观察正则更强的展开效果：提高 `--var-w` / `--cov-w`；注意 MSE 可能继续上升（表示展开与预测误差的权衡）。
- 想测试更长训练对收缩的影响：提高 `--steps`；本实验未做该扫描，结果需重新跑并写入新 JSON。
