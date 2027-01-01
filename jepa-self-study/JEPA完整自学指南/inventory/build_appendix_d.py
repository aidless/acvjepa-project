#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从统一清单生成主文档附录 D 片段（导航 + 优先级），并插入主 MD。"""
import json, os, collections, re

BASE = os.path.dirname(os.path.abspath(__file__))
ZH = os.path.dirname(BASE)
MAIN = os.path.join(ZH, "JEPA完整自学指南-从零到前沿-20261227.md")

rows = [json.loads(l) for l in open(os.path.join(BASE, "jepa-inventory-all.jsonl"), encoding="utf-8") if l.strip()]
by_id = {r["id"]: r for r in rows}
stats = collections.Counter(r["group"] for r in rows)
ev = collections.Counter(r["evidence_level"] for r in rows)

GNAME = {
 "G1": "官方谱系、表征学习与理论/其他模态",
 "G2": "动作条件世界模型、规划、机器人控制与 Agent 应用",
 "G3": "代码库、框架与复现实现",
 "G4": "数据集、基准、评测与模型权重",
 "G5": "教程、课程、博客、视频与中文资料",
}
PICK = {
 "G1": ["P001","P002","P003","P004","P005","P023","P012","P013","P009"],
 "G2": ["P007","P008","P014","P016","P025","P026","P006","P033","P041","P027"],
 "G3": ["C001","C002","C003","C008","C009","C011","C026","C025"],
 "G4": ["C029","C030","C031","C037","C038","C036"],
 "G5": ["R001","R002","R004","R005","R024","R026","R027","R037"],
}

def short(t, n=70):
    t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) <= n else t[:n] + "…"

L = []
L.append("## 附录 D 公开 JEPA 研究全景盘点与优先级（2026-12-27 检索截止）\n")
L.append("> **非穷尽声明**：本附录是独立“公开 JEPA 研究全景盘点”的导航页。完整清单共 **%d 条**"
         "（论文 49、代码/数据/权重 42、教程与中文资源 40），随书交付可筛选的 "
         "`inventory/jepa-research-inventory.csv`（UTF-8 BOM）、`inventory/jepa-inventory-all.jsonl` "
         "与 `inventory/JEPA公开研究全景盘点-20261227.md`（含每条的标题、机构/作者、年份、链接、"
         "代码状态、许可证/依赖、核心贡献、局限、适合读者与证据等级）。JEPA 方向 2025–2026 年"
         "预印本增长极快，**本盘点不可能声称穷尽全网**；未检索到不等于不存在，无法访问/未找到项"
         "在清单中显式标注。全部预印本数字均未经本机独立复现。\n" % len(rows))

L.append("### D.1 证据等级与分组统计\n")
L.append("证据等级：论文页已核验 %d、代码已核验 %d、页面已核验 %d、仅搜索摘要 %d、无法访问 %d、未找到 %d。\n" % (
    ev["paper_verified"], ev["code_verified"], ev["page_verified"],
    ev["abstract_only"], ev["inaccessible"], ev["not_found"]))
L.append("| 分组 | 条数 | 内容 |\n|---|---:|---|")
desc = {
 "G1": "LeCun 立场论文、I/V-JEPA、V-JEPA 2、LeJEPA、EB-JEPA，以及正则化、可识别性与音频/时序/视觉-语言等其他模态。",
 "G2": "动作条件世界模型、潜空间规划、技能/分层、机器人操作与导航、文本 Agent/工具调用/语言推理。",
 "G3": "官方仓库、论文配套仓库、社区实现与综合框架（含许可证与依赖）。",
 "G4": "训练/评测数据集、机器人与离线 RL 基准、官方权重入口。",
 "G5": "官方博客、LeCun 讲座、论文解读、代码 walkthrough、综述与中文视频/文章。",
}
for g in ["G1","G2","G3","G4","G5"]:
    L.append(f"| {g} {GNAME[g]} | {stats[g]} | {desc[g]} |")
L.append("")

L.append("### D.2 各组代表条目（完整 131 条见配套清单）\n")
for g in ["G1","G2","G3","G4","G5"]:
    L.append(f"**{g} {GNAME[g]}**\n")
    L.append("| ID | 标题 | 年份 | 证据/代码 |\n|---|---|---:|---|")
    for pid in PICK[g]:
        r = by_id[pid]
        code = {"verified":"代码已核验","abstract_only":"仅摘要","not_found":"未找到","n_a":"不适用"}.get(r["code_status"], r["code_status"])
        L.append(f"| {pid} | {short(r['title'])} | {r.get('year') or '—'} | {r['evidence_level']}；{code} |")
    L.append("")

L.append("""### D.3 分优先级学习路径（与第 16 章路线图互补）

- **P0 入门（1–2 周）**：官方博客 R001/R002/R004 与中文入门 R026/R027 建立直觉；运行 `minimal_jepa_numpy.py` 对照 `jepa_toy_results.md` 理解动作条件、EMA、正则的作用（合成玩具实验，非真实 JEPA 训练）。
- **P1 核心论文与官方代码（3–6 周）**：P001 立场 → P002 I-JEPA → P003 V-JEPA → P004 V-JEPA 2 → P005 LeJEPA；配套 C001/C002/C003/C008。机制理解补 P012（LeJEPA 何时学到世界模型）、P013（Good Views）、P009（PolarReg）、P020（AP-JEPA）。
- **P2 动作条件世界模型/规划/Agent（6–12 周）**：P007 LeWM + C009（MIT）→ P023 EB-JEPA + C004（Apache-2.0）→ P008 Skill-JEPA、P016 H-JEPA、P014 Planning from Imitation、P011 One-Step Proxy、P010 JEPA-TTT（NeurIPS 2026 WM-PAI Workshop，非主会）→ P025 RoboJEPA/P026 TD-JEPA/P031 VLA-JEPA → P006 Agentic-JEPA（无公开 arxiv，“40%”数字无出处，禁止引用）、P033 LLM-JEPA、P041 LR-JEPA。
- **P3 前沿跟踪与复现（研究者持续）**：2025–2026 新方法 P018/P019/P021/P027/P029/P030/P032/P034/P042/P043/P044/P045；复现框架 C011 stable-worldmodel（MIT）、C026 pytorch-world（Apache-2.0）、C025 CleanJepa、C010 lejepa-identifiability（MIT）；数据与评测 C029 OGBench、C030 NAVSIM、C034 Meta-World、C031–C033 数据集、C036–C040 权重；综述 R037–R040 导航。

**优先级排序原则**：① 官方一手 + 代码已核验且许可证清晰（MIT/Apache-2.0）优先；② 代码已核验但为 CC BY-NC 4.0 非商业许可者可学习、不可直接商用（如 C001/C002/C007/C008）；③ 论文页已核验但无代码者先读论文再决定复现投入；④ 仅搜索摘要/无法访问/未找到条目与 NOASSERTION 许可证（如 robo_jepa、td_jepa、cjepa）不得作为确定事实或商用依据，商用前须自行向作者确认授权。

### D.4 配套文件与筛选方法

- `inventory/jepa-research-inventory.csv`：131 行 × 20 列，UTF-8 BOM，Excel/飞书表格直接打开；可按 `group`（G1–G5）、`category`、`evidence_level`、`license`、`target_reader` 筛选；`related_ids` 给出同论文/同仓库的跨表关联。
- `inventory/jepa-inventory-all.jsonl`：同数据的 JSONL 版本，便于脚本处理。
- `inventory/JEPA公开研究全景盘点-20261227.md`：按 G1–G5 分组的完整 Markdown 表（含每条局限与适合读者）、未找到/存疑清单与本路径完整版。
- 三路原始清单：`papers.jsonl`（49）、`code-and-data.jsonl`（42）、`resources.jsonl`（40）及各自 summary。

### D.5 明确存疑/未找到项（不得当作“不存在”）

- `facebookresearch/xwm`、`apple/ml-dino-wm` 多组检索均未命中（not_found）；DINO-WM 可核验代码为社区镜像 `gaoyuezhou/dino_wm`（MIT），`torch-world` 实为 PyPI 包名、对应 `latent-horizon/pytorch-world`。
- AdaJEPA、RoboJEPA、DINO-WM 等已在论文清单收录；其中 RoboJEPA/TD-JEPA/Skill-JEPA 等仓库许可证为 NOASSERTION/缺失，商用前自查。
- Agentic-JEPA 无公开 arxiv 编号与会议录用记录，环境数量在摘要/README/表格间不一致，正文只写“若干自建合成文本环境”。
- AMI Labs 截至 2026-12-27 仅核实到署名预印本（如 H-JEPA），无商业产品/官方权重；融资估值属第三方媒体报道，未写死数字。

---

*（全书完。所有未证实项与限制边界已在正文证据标签、附录 B/C/D 中标注。）*
""")

appendix = "\n".join(L)

with open(MAIN, encoding="utf-8") as f:
    text = f.read()

# 幂等：若已存在附录 D，先整段移除（从附录 D 标题到文件末尾）
idx = text.find("## 附录 D")
if idx != -1:
    text = text[:idx].rstrip() + "\n\n"

old_end = "---\n\n*（全书完。所有未证实项与限制边界已在正文证据标签与附录 B 中标注。）*"
if old_end in text:
    text = text.replace(old_end, appendix)
else:
    # 兜底：用正则替换最后一行；若已无结尾标记（如刚移除旧附录 D），直接追加
    new_text, n = re.subn(r"\n---\n\n\*（全书完.*?）\*\s*$", "\n" + appendix, text, flags=re.S)
    text = new_text if n else text.rstrip() + "\n\n" + appendix

with open(MAIN, "w", encoding="utf-8") as f:
    f.write(text)

print("appended chars:", len(appendix))
print("main chars now:", len(text))
