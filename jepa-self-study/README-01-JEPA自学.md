# 01 · JEPA 自学

12-27 全天最大的一条线（board.md 里 9 个 JEPA 任务）。分四块：

| 目录/文件 | 说明 |
|---|---|
| `项目状态.md` | **JEPA 项目 owner 状态与路线**（lead，2026-12-29 起）：职责范围、当前测试数、核心数字、路线图与工作约定。 |
| `JEPA完整自学指南/` | 《从零到前沿：JEPA 完整自学指南》20 章 + 3 附录、约 5 万字、337 个公式块；含 `JEPA完整自学指南-从零到前沿-20261227.docx` 与 `.md`；`jepa-learning-kit/` + `.zip` 是可运行代码包；`inventory/` 是研究全景盘点（131 条记录，49 篇论文核验、25 条校正）；`P0精读笔记-零信息基线审计-20261227.md`、`evidence-memo-20261227.md` 是配套核查。 |
| `agent-transition-bench/` + `.zip` | agent-transition-bench（atb）：12-27 从 P0–P4 迭代到 P8（P2b、P5 神经 JEPA、P6 SIGReg、P7 真实轨迹、P8 真实向量门禁，测试 22→71）；**12-29 新增 P9（动力学偏移 TTT/OOD）、P9b（MLP TTT）、P9c（留一环境 OOD 校准）、P10（观测设定表征 TTT）、P10b（解码器地板诊断）、P10c（容量诊断）、P10d（最后容量点 z=32，P10 线收口）、P10e（readout 损失空间诊断）、P10f（z=32×readout 损失交互）、P10g（在线 encoder 适应诊断）、shift 剂量扫描、真实流门禁（含 LOEO 校准选项）与证据台账审计门（95 条），测试 154**；入口 `README.md`、`run_all_demo.sh`。 |
| `AC-VJEPA研究档案/` | 原 `acvjepa-project` 的研究笔记/代码（去掉 .git 与缓存）：AC-VJEPA 部署蓝图、Jetson 量化、Sim-to-Real、双臂机器人、故障注入；12-27 两份《JEPA深度研究》，**12-29 新增研究三（TTT/OOD）、研究四（神经 TTT/剂量/真实流，含 P9c 与真实流 LOEO 补记）与研究五（观测设定表征 TTT，含 P10b/P10c/P10d/P10e/P10f/P10g 补记）**。 |

快速入口：
- 12-27 两份研究笔记：`AC-VJEPA研究档案/JEPA深度研究-二-动作条件与Agent世界模型-20261227.md`、`JEPA深度研究-记忆预测与Agent评测-20261227.md`
- 12-29 新增：`AC-VJEPA研究档案/JEPA深度研究-三-测试时适应与OOD门禁-20261229.md`（对应 `atb/p9_ttt_shift.py`）、`AC-VJEPA研究档案/JEPA深度研究-四-神经TTT剂量与真实流门禁-20261229.md`（对应 `atb/p9b_neural_ttt.py`、`atb/p9_shift_sweep.py`、`atb/p9_real_stream.py`）
- 12-29 继续：`AC-VJEPA研究档案/JEPA深度研究-五-表征TTT观测与直接基线-20261229.md`（对应 `atb/p10_rep_ttt.py`）
- owner 状态与下一里程碑：`项目状态.md`（P9c、P10、P10b、P10c、P10d 与真实流 LOEO 均已有补记；下一步为整体回归与交接审计，真实数据到位后再校准阈值）
- 交接摘要与回归审计：`交接摘要-20261229.md`（状态、证据地图、审计记录、复现命令、下一步；证据台账 `python3 -m atb.audit_numbers` 95/95）
- 完整历史（git bundle）：`../99-原始记录/周备份-20261226/acvjepa-project-git-history-20261226.bundle`
