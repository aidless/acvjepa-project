#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合并 papers/code/resources 三路 JSONL，生成统一 JSONL / CSV / 全景 Markdown。
检索截止 2026-12-27。仅做格式合并与确定性字段回填，不新增任何事实。"""
import json, csv, re, os, collections

BASE = os.path.dirname(os.path.abspath(__file__))
ACCESSED = "2026-12-27"

def load(name):
    rows = []
    with open(os.path.join(BASE, name), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

P = load("papers.jsonl")
C = load("code-and-data.jsonl")
R = load("resources.jsonl")

# ---- 分组：对应用户建议的五大类（G1 官方谱系/表征与理论；G2 动作条件世界模型/规划/机器人/Agent；
#      G3 代码库/框架/复现；G4 数据集/基准/权重；G5 教程/课程/博客/视频/中文）----
def group_of(r):
    if r["id"].startswith("P"):
        if r["category"] in ("wm_planning", "robotics_control", "agent_application"):
            return "G2"
        return "G1"
    if r["id"].startswith("C"):
        if r["type"] in ("dataset", "benchmark", "weights"):
            return "G4"
        return "G3"
    return "G5"

GROUPS = [
    ("G1", "官方谱系、表征学习与理论/其他模态",
     "LeCun 立场论文、I-JEPA/V-JEPA/V-JEPA 2/LeJEPA/EB-JEPA 等官方方法，以及正则化、可识别性、其他模态（音频/时序/视觉-语言）等表征方向。"),
    ("G2", "动作条件世界模型、规划、机器人控制与 Agent 应用",
     "以动作条件预测、潜空间规划、分层/技能、机器人操作与导航、文本 Agent/工具调用/语言推理为核心的方法论文。"),
    ("G3", "代码库、框架与复现实现",
     "官方仓库、论文配套仓库、社区实现与综合框架；含许可证、依赖、代码核验状态。"),
    ("G4", "数据集、基准、评测与模型权重",
     "JEPA 训练/评测常用数据集、机器人与离线 RL 基准、官方权重下载入口。"),
    ("G5", "教程、课程、博客、视频与中文资料",
     "官方博客、LeCun 讲座、论文解读、代码 walkthrough、综述与中文视频/文章。"),
]

# ---- 确定性回填：论文 code_url 命中某仓库时，借用其已核验许可证 ----
repo_license = {}
for r in C:
    u = (r.get("code_url") or r.get("url") or "").rstrip("/")
    if u:
        repo_license[u] = r.get("license", "")
        repo_license[u.lower()] = r.get("license", "")

def norm_url(u):
    return (u or "").strip().rstrip("/").lower()

all_rows = []
for src, rows in (("paper", P), ("code", C), ("resource", R)):
    for r in rows:
        r = dict(r)
        r["source_file"] = {"paper": "papers.jsonl", "code": "code-and-data.jsonl",
                            "resource": "resources.jsonl"}[src]
        r["group"] = group_of(r)
        if not r.get("license") and r.get("code_url"):
            lic = repo_license.get(norm_url(r["code_url"])) or repo_license.get(r["code_url"].rstrip("/"))
            if lic:
                r["license"] = lic
                r["notes"] = (r.get("notes", "") + "；许可证据配套仓库记录回填").strip("；")
        # 统一空值
        for k in ("authors_org", "year", "url", "paper_url", "code_url", "license",
                  "dependencies", "core_contribution", "limitations", "target_reader",
                  "notes"):
            if r.get(k) is None:
                r[k] = ""
        r["accessed"] = ACCESSED
        all_rows.append(r)

# ---- 跨文件关联（同 URL 或同论文 arxiv）----
by_paper_url = collections.defaultdict(list)
for r in all_rows:
    for u in (r.get("paper_url"), r.get("url")):
        if u and "arxiv.org" in u:
            m = re.search(r"(\d{4}\.\d{4,5})", u)
            if m:
                by_paper_url[m.group(1)].append(r["id"])
for r in all_rows:
    refs = set()
    for u in (r.get("paper_url"), r.get("url")):
        if u and "arxiv.org" in u:
            m = re.search(r"(\d{4}\.\d{4,5})", u)
            if m:
                refs.update(by_paper_url.get(m.group(1), []))
    refs.discard(r["id"])
    r["related_ids"] = ";".join(sorted(refs))

# ---- 统一字段顺序 ----
COLUMNS = ["group", "id", "type", "category", "title", "authors_org", "year",
           "url", "paper_url", "code_url", "code_status", "license", "dependencies",
           "core_contribution", "limitations", "target_reader", "evidence_level",
           "related_ids", "accessed", "notes", "source_file"]

# ---- 写统一 JSONL ----
with open(os.path.join(BASE, "jepa-inventory-all.jsonl"), "w", encoding="utf-8") as f:
    for r in all_rows:
        f.write(json.dumps({k: r.get(k, "") for k in COLUMNS}, ensure_ascii=False) + "\n")

# ---- 写 CSV（utf-8-sig 便于 Excel 直接打开）----
with open(os.path.join(BASE, "jepa-research-inventory.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    for r in all_rows:
        w.writerow({k: r.get(k, "") for k in COLUMNS})

# ---- 统计 ----
stats = {
    "total": len(all_rows),
    "by_group": dict(collections.Counter(r["group"] for r in all_rows)),
    "by_evidence": dict(collections.Counter(r["evidence_level"] for r in all_rows)),
    "by_type": dict(collections.Counter(r["type"] for r in all_rows)),
    "papers": len(P), "code": len(C), "resources": len(R),
}
print(json.dumps(stats, ensure_ascii=False, indent=1))

# ---- 生成全景 Markdown 表 ----
def md_escape(s):
    s = str(s or "").replace("|", "\\|").replace("\n", "<br>")
    return s

EVID_CN = {
    "paper_verified": "论文页已核验", "code_verified": "代码已核验",
    "abstract_only": "仅搜索摘要", "page_verified": "页面已核验",
    "inaccessible": "无法访问", "not_found": "未找到",
}
CODE_CN = {"verified": "已核验", "abstract_only": "仅摘要", "not_found": "未找到",
           "n_a": "不适用"}

def row_md(r):
    link = f"[链接]({r['url']})" if r.get("url") else "—"
    code = CODE_CN.get(r.get("code_status"), r.get("code_status") or "—")
    lic = r.get("license") or "—"
    ev = EVID_CN.get(r["evidence_level"], r["evidence_level"])
    year = r.get("year") or "—"
    return "| {id} | {title} | {year} | {org} | {link} | {code}；{lic} | {ev} | {core} | {lim} | {reader} |".format(
        id=r["id"], title=md_escape(r["title"])[:120], year=year,
        org=md_escape(r["authors_org"])[:48], link=link, code=code, lic=md_escape(lic)[:36],
        ev=ev, core=md_escape(r["core_contribution"])[:220],
        lim=md_escape(r["limitations"])[:220], reader=r.get("target_reader", "—"))

HEADER = ("| ID | 标题 | 年份 | 机构/作者 | 链接 | 代码；许可证 | 证据等级 | 核心贡献 | 局限 | 适合读者 |\n"
          "|---|---|---|---|---|---|---|---|---|---|")

out = []
out.append("# 公开 JEPA 研究全景盘点（2026-12-27 检索截止）\n")
out.append("> **非穷尽声明**：本清单由三路并行检索（论文方法 / 代码与数据 / 教程与中文资料）汇总而成，"
            f"共 **{stats['total']} 条**记录（论文 {stats['papers']}、代码与数据 {stats['code']}、学习资源 {stats['resources']}）。"
            "JEPA 方向 2025–2026 年预印本增长极快，**本清单不可能声称穷尽全网**；未检索到的方法不等于不存在，"
            "已检索但无法访问/未找到的条目在表中显式标注。所有结论以 2026-12-27 可访问页面为准，"
            "预印本结果均未经本机独立复现。\n")
out.append("## 0. 怎么用这张表（证据等级与筛选）\n")
out.append("- **论文页已核验 / 代码已核验 / 页面已核验**：本次实际打开过对应 arXiv、GitHub 或官方页面；"
            "其中“代码已核验”表示仓库存在性、许可证与 README 信息经页面确认（未克隆、未安装、未训练）。\n"
            "- **仅搜索摘要**：仅由搜索结果摘要确认标题/链接，页面未成功打开，细节（日期、数字、许可证）需二次核验。\n"
            "- **无法访问 / 未找到**：页面被登录墙/限流拦截，或多组检索词均未命中；**不得据此判断其不存在**。\n"
            "- 代码状态：已核验 / 仅摘要 / 未找到 / 不适用。许可证中 `CC BY-NC 4.0` 为**非商业许可**，"
            "`NOASSERTION` 表示 GitHub 未给出明确许可证，**商用前必须自行向作者确认授权**。\n"
            "- 可筛选版本：同目录 `jepa-research-inventory.csv`（UTF-8 BOM，Excel/飞书表格可直接打开，"
            "可按 group/category/evidence_level/license/target_reader 筛选）与 `jepa-inventory-all.jsonl`。\n")
out.append("**分组计数**：\n")
for gid, gname, _ in GROUPS:
    out.append(f"- {gid} {gname}：{stats['by_group'].get(gid,0)} 条")
out.append("")

for gid, gname, desc in GROUPS:
    rows = [r for r in all_rows if r["group"] == gid]
    out.append(f"## {gid} {gname}（{len(rows)} 条）\n")
    out.append(desc + "\n")
    out.append(HEADER)
    for r in rows:
        out.append(row_md(r))
    out.append("")

# 未找到/存疑汇总
out.append("## 6. 未找到、无法访问与存疑项（禁止当作“不存在”）\n")
out.append("| ID | 名称 | 状态 | 说明 |\n|---|---|---|---|")
for r in all_rows:
    if r["evidence_level"] in ("not_found", "inaccessible") or r["code_status"] == "not_found":
        out.append(f"| {r['id']} | {md_escape(r['title'])} | {EVID_CN.get(r['evidence_level'],r['evidence_level'])} | {md_escape(r.get('notes',''))[:300]} |")
out.append("")

# 学习路径与优先级（与主文档附录 D 同源，这里写完整版）
out.append("## 7. 分优先级学习路径\n")
out.append("""
### P0 入门（约 1–2 周）：先建立直觉，不碰训练
1. 官方博客：R001（I-JEPA）、R002（V-JEPA）、R004（LeCun 愿景）；中文入门视频 R026/R027。
2. 讲座：R005/R007（LeCun 关于 JEPA 与世界模型的演讲，注意多为摘要级核验）。
3. 动手：运行本项目 `minimal_jepa_numpy.py`（NumPy 玩具实验，无需 GPU/torch），
   对照 `jepa_toy_results.md` 理解动作条件、EMA 与正则各自的作用；**该实验不构成真实 JEPA 训练**。

### P1 核心论文与官方代码（约 3–6 周）：读懂主线
1. 立场：P001（LeCun 2022）。
2. 表征主线：P002 I-JEPA → P003 V-JEPA → P004 V-JEPA 2 → P005 LeJEPA；
   配套仓库 C001（ijepa，CC BY-NC）、C002（jepa）、C003（vjepa2，MIT）、C008（lejepa，CC BY-NC）。
3. 机制与正则：P012 When Does LeJEPA Learn a World Model、P013 Good Views、P009 PolarReg、P020 AP-JEPA。
4. 每篇按“输入空间→预测目标→编码器/预测器/EMA→损失与防坍缩→实验与局限”五栏做笔记。

### P2 动作条件世界模型、规划与 Agent（约 6–12 周）：进入应用
1. 轻量动作条件基线：P007 LeWM + C009（lucas-maes/le-wm，MIT）；P023 EB-JEPA + C004（Apache-2.0）。
2. 技能与分层：P008 Skill-JEPA、P016 H-JEPA、P028 Sub-JEPA。
3. 规划与模仿：P014 Planning from Imitation、P011 One-Step Proxy、P010 JEPA-TTT（Workshop 论文）。
4. 机器人/控制：P025 RoboJEPA、P026 TD-JEPA、P031 VLA-JEPA、P017 AD-E2E-JEPA；
   对应 C005/C006/C020/C019，注意 robo_jepa/td_jepa 许可证为 NOASSERTION，商用前自查。
5. 语言与 Agent：P006 Agentic-JEPA（无公开 arxiv，数字需谨慎）、P033 LLM-JEPA（C012，Apache-2.0）、P041 LR-JEPA。

### P3 前沿跟踪与复现（研究者，持续）
1. 2025–2026 新方法：P018 SpecWM、P019 CTWM、P021 Short Hops Long Plans、P027 DINO-WM、
   P029 Hamiltonian JEPA、P030 LpWM、P032 C-JEPA、P034 AdaJEPA、P042 DT-JEPA、P043 Delta-JEPA、P044 Sparse-TD-JEPA、P045 LeHami。
2. 复现框架：C011 stable-worldmodel（MIT）、C026 latent-horizon/pytorch-world（Apache-2.0）、
   C025 CleanJepa、C010 klindtlab/lejepa-identifiability（MIT）。
3. 数据与评测：C029 OGBench、C030 NAVSIM、C034 Meta-World、C035 规划环境集、
   C031 DROID/C032 Kinetics/C033 ImageNet；权重 C036/C037/C038/C040。
4. 综述导航：R037–R040（世界模型/具身/机器人操作综述），先读综述再按图索骥。

### 优先级排序原则
- **第一优先**：官方一手论文/博客 + 代码已核验且许可证清晰（MIT/Apache-2.0）的仓库；
- **第二优先**：代码已核验但非商业许可（CC BY-NC）的官方仓库，可学习不可直接商用；
- **第三优先**：论文页已核验但无代码/代码未核验的方法，先读论文再决定是否投入复现；
- **谨慎使用**：仅搜索摘要、无法访问、未找到的条目；NOASSERTION 许可证与无 arxiv 编号的预印本
  （如 Agentic-JEPA）不得作为确定事实或商用依据。
""")

with open(os.path.join(BASE, "JEPA公开研究全景盘点-20261227.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(out))

print("written:", os.path.join(BASE, "JEPA公开研究全景盘点-20261227.md"))
