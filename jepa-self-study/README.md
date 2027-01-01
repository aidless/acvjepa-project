# JEPA 自学与 agent-transition-bench（自 2026-12-29 接入）

本目录把 DSH 工作区里 `豆包工作档案-20261227/01-JEPA自学/` 的 JEPA 自学交付快照接入 `acvjepa-project`：

- **AC-VJEPA 深研笔记**：`research/`（JEPA 深度研究二～五；三～五为 2026-12-29 新增，对应测试时适应/OOD、神经 TTT、表征学习版 TTT）。
- **`agent-transition-bench/`（atb）**：NumPy + 标准库、纯离线的 Agent 状态转移评测工具包，P0–P10g 全部落盘，147/150/154 tests 均记录在 `项目状态.md`；当前 **154 tests OK**。
- **`JEPA完整自学指南/`**：20 章自学指南 + 学习工具包 + 证据清单（`inventory/`）。
- **`项目状态.md` / `交接摘要-20261229.md`**：owner 状态、审计记录、证据地图、下一步。
- `agent-transition-bench.zip`：工作区原样打包（321 文件 / 885,172 B）。

## 快速验证

```bash
cd agent-transition-bench
python3 -m unittest discover -s tests     # 154 tests OK
python3 -m atb.audit_numbers              # 95/95 PASS（文档数字 vs 发货 JSON 台账）
bash run_all_demo.sh                      # 全 demo 回归（会往 outputs/ 追加时间戳产物）
```

## 边界（必须随结果一起读）

- **全部结果都是合成玩具**：没有真实 Agent 轨迹、真实嵌入或训练好的 JEPA 模型；`agent-transition-bench` 只做离线评测/聚合，不控制 Agent、不执行闭环。
- **P10 线是负结果收口**：容量、解码器非线性、readout 损失空间、在线 encoder 适应都被逐个单因素诊断排除；合成观测设定下表征 TTT 仍输给直接观测 MLP-TTT（最佳已知配置 z=32 readout 0.0717 vs direct 0.0449）。结论只对本包合成协议成立，不能外推真实 JEPA。
- **真实流门禁**（`atb.p9_real_stream`）已含 `calibration=loeo` 选项，但只在合成 fixture 上验证；**没有真实四角色 JSONL**，所以阈值校准与真实数据结论尚未做。
- 数值台账审计（`atb/audit_numbers.py`）保证文档引用数字可复算（95/95），不重跑实验。

上游工作区：`豆包工作档案-20261227/01-JEPA自学/`；本目录是 2026-12-29 的交付快照，后续更新以工作区为准并同步到这里。
