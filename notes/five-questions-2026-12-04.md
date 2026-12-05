# AC-VJEPA · 五问（full 级）· 2026-12-04

> 题面：`python3 ../scripts/five_questions.py prompt --project acvjepa-project`（通用约束 7 条 + 五条）。
> 基线：HEAD `fdd08ae`，Python 3.12.3，torch `2.14.1+cu130`（仓库 pin `2.5.1+cu121`），16 核共享机。
> 只跑亚分钟、CPU、无网络的东西；GPU/DDP/CUDA 重活一律「未测量」。

## 0. 基线（先测量再动手）

| 命令 | 关键输出原文 |
|---|---|
| `python3 -m pytest test_*.py tests/ -q` | `19 passed in 4.81s` |
| `python3 -m unittest ac_vjepa_fault_injection_tests -v` | `Ran 6 tests in 1.582s` / `OK` |
| `PATH=/tmp/fq/bin:$PATH ARTIFACT_DIR=/tmp/fq/artifacts bash scripts/run_offline_chaos_contract.sh` | `Ran 6 tests in 0.142s` / `OK`，`CONTRACT_EXIT=0`，14 个产物全非空 |
| 规模 | 顶层 py `13,894` 行（50 个模块）+ scripts/tests → `15,360` 行；md 178 篇 |

`make eval` 依赖 `python` 别名，本机只有 `python3`（`command -v python` 为空）。这是下文第 3 节 P0 的引子。

## 第 1 节：把性能提升 100 倍 —— 不采纳（实测上限 12.7×，且要拿持久性换）

测的是本仓唯一有真实 IO 的写路径：`multimodal_hitl_tamper_evident_ledger.py` 的 `append_event()`。

```bash
python3 /tmp/fq/bench_hitl.py     # 临时目录 SQLite，每轮重建库，payload 相同
```
```
append_event n=100     259.2 ms total    2591.6 us/event    385.9 events/s
append_event n=400    1314.7 ms total    3286.7 us/event    304.3 events/s
Ed25519 sign only   2000x  129.8 ms   64.9 us/sign
bare WAL commit    400x 1432.0 ms 3579.9 us/commit
```

三种改法的实测（`/tmp/fq/bench_hitl2.py`，N=400）：
```
A baseline             3507.3 us/event    285.1/s
B sync=NORMAL           276.2 us/event   3621.0/s     ← 12.7×
C batched 1 commit      464.9 us/event   2151.1/s     ← 7.5×
```
内存库对照：`:memory:` `550.3 us/event`（1817/s）vs 磁盘 `8350.0 us/event`（120/s，同机不同时刻 3.5ms→8.4ms，IO 抖动大）。

裁决：**不采纳**。100× 要求 ≤35 µs/event，而单次 Ed25519 签名本身已 64.9 µs（2000 次实测）——即使零 IO 也到不了；瓶颈是 WAL 提交 fsync（裸 SQLite 3.58 ms/commit，占 `append_event` 的 ~100%），位于 `multimodal_hitl_tamper_evident_ledger.py:388`（`BEGIN IMMEDIATE`）与 `:398`（`COMMIT`）。唯一到 12.7× 的路子是 `PRAGMA synchronous=NORMAL`，那是把「逐条事件 durable」降成「崩溃可能丢最后几条」——审计账本的全部价值就在这条语义上，按通用约束第 2 条不得为凑倍数改口径。真实收益建议：批提交（7.5×）只在导入历史数据这类非在线路径用，且必须显式标注持久性窗口。

## 第 2 节：删掉一半代码、保留功能 —— 不采纳（硬上限 47%，且删的是交付物）

```bash
# import 图：多少个顶层模块被别的模块 import
python3 - <<'PY'  # 全文见 /tmp/fq（结果如下）
PY
```
```
standalone (imported by 0): 30 files, 6478 lines
library (imported >=1):    20 files, 6722 lines
total py lines: 13894
```
6478/13894 = **46.6%**：这已经是「把没有任何模块 import 的文件全删」的物理上限，仍够不到 50%。而死代码净额只有 `ruff --select F841` 的 9 个未用局部变量 + 5 处 B023 等，合计远不到 0.1%。

更关键：这 30 个 standalone 模块不是死代码，它们是交付物本体——每个对应一篇运维手册，其中 11 个被 `scripts/run_offline_chaos_contract.sh:14-29` 当 CI 证据逐个执行（`threadsafe_checkpoint_load_gate.py`、`checkpoint_cache_load_shedding_simulator.py` 等）。删掉=缩功能，按通用约束第 2 条作废。

## 第 3 节：找出所有边界与漏洞 —— 采纳 2 项

### 3.1 已修 P0：离线契约脚本在失败时静默变绿（`scripts/run_offline_chaos_contract.sh:1-3`）

修前证据（无 `python` 别名的机器，正是本机）：
```bash
env -i PATH=/usr/bin:/bin HOME=/tmp ARTIFACT_DIR=/tmp/fq/art2 sh scripts/run_offline_chaos_contract.sh; echo "EXIT=$?"
# scripts/run_offline_chaos_contract.sh: 8: python: not found   (×12)
# EXIT=0
find /tmp/fq/art2 -size +0 | wc -l   # → 1
ls /tmp/fq/art2 | wc -l              # → 12   （12 个 txt 里 11 个 0 字节）
```
根因：`set -eu` 不含 `pipefail`，`python … | tee f` 的失败被 `tee` 的 0 覆盖 → 契约「全绿」而一条检查都没跑。

修复（2 行）：`#!/usr/bin/env sh` → `#!/usr/bin/env bash`，`set -eu` → `set -euo pipefail`。CI 是 `ubuntu-24.04` + `setup-python`（`python` 别名存在），镜像 `python:3.11-slim-bookworm` 自带 bash，不引入新依赖。

修后双向验证：
```bash
env -i PATH=/usr/bin:/bin HOME=/tmp ARTIFACT_DIR=/tmp/fq/art4 bash scripts/run_offline_chaos_contract.sh; echo "EXIT_noalias=$?"
# scripts/run_offline_chaos_contract.sh: line 8: python: command not found
# EXIT_noalias=127                                  ← fail-closed
PATH=/tmp/fq/bin:$PATH ARTIFACT_DIR=/tmp/fq/art3 bash scripts/run_offline_chaos_contract.sh; echo $?
# 0；find /tmp/fq/art3 -size +0 | wc -l → 14，ls | wc -l → 14
PATH=/tmp/fq/bin:$PATH make eval; echo "MAKE_EXIT=$?"      # → MAKE_EXIT=0
```

### 3.2 未修（待办）P1：门禁断言依赖线程调度，实测 4/28 失败

`threadsafe_checkpoint_load_gate.py:272` `assert sources.count("singleflight_follower") == 31`，配套 `:262 timeout_seconds=2`、`:267 future.result(timeout=3)`：
```
plain run1..10 => pass=7 fail=3
=== FAIL rc=1 on run 18 ===
  File "/home/liuzewen/F:\deepseek/acvjepa-project/threadsafe_checkpoint_load_gate.py", line 272, in run_smoke_test
    assert sources.count("singleflight_follower") == 31
AssertionError
```
共享机上 32 线程里若有线程错过 `start.wait(timeout=1)` 或走 hit 路径，「恰好 31 个 follower」就不成立。这个脚本是 `make eval` 契约的第 3 步 → CI 会随机红。真正的安全不变量是 `:274 max_durable_inflight == 1`（同 key 只允许一次 durable load），建议断言改锚在它 + `len(results)==32` 上，并把 2s/3s 超时改成可注入参数。属「放宽/改写断言」，非我基线授权范围，留待办。

### 3.3 未修 P1：git 里 `100644`，却被 compose/k8s 当可执行文件调用

`git ls-files -s scripts/run_offline_chaos_contract.sh` → `100644`；而 `docker-compose.local-chaos.yml:92` 写 `command: ["/bin/sh","-ec","ARTIFACT_DIR=/tmp/artifacts scripts/run_offline_chaos_contract.sh && …"]`、`k8s/chaos-lab/offline-chaos-contract.yaml:62` 同样直接执行该路径。Linux checkout 上实测 `Permission denied`（`EXIT_noalias=126`）；Windows 开发机（`VERIFY_RESULTS.md:1` 记录环境是 Windows 11）挂载后无需 exec 位，所以历史验证没暴露这件事。修法一行：`git update-index --chmod=+x` 或 Dockerfile 里 `chmod +x`。

### 3.4 未修 P2：循环内定义闭包（ruff B023），当前无害、改法即错

`resumable_generate_worker.py:100` 的 `def upload()` 捕获循环变量 `episode_dir` / `request`；`topology_aware_update_plan.py:449,451` 的 `estimated_finish` 捕获 `item`。当前两处都在同一轮内立即调用，所以结果正确；但 `retry_with_backoff` 一旦改成排队/延迟执行，就会上传**上一个** episode。修法一行（`lambda d=episode_dir: …`）但需要一条「延迟调用」测试才有意义，留待办。

### 3.5 覆盖率实测 66%，大模块是空洞

在 `/tmp/fq/acv` 副本里跑（工作区根名含反斜杠会让 coverage 报 `No source for code`）：
```bash
python3 -m coverage run --branch -m pytest test_*.py tests/ -q   # 19 passed
# 再逐个 coverage run -a 11 个契约 demo
python3 -m coverage report --sort=cover | tail -1
# TOTAL  3429  998  660  149  66%
```
低覆盖：`dynamic_nccl_update_plan_train.py 14%`（239 stmts）、`ac_vjepa_core.py 37%`（324）、`distributed_training_observability.py 38%`（172）；`tests/` 目录只有 `test_repo_hygiene.py` 一个文件。

## 第 4 节：假设无限时间、重审方案 —— 不采纳重写，点名三处最贵

重写不划算：19+6 测试绿、契约 12 步可复现、11 个 demo 有真断言。真正的成本在结构，按收益排序：

1. **三个入口**：`Makefile:7 eval` / `verify_all.ps1`（PowerShell，Linux 跑不了）/ `.github/workflows/failpoint-chaos-ci.yml`。三者语义应只有一个实现，其余两个只做 `bash scripts/…` 转发。当前 `make eval` 的 `python` 依赖就是这个分裂的症状。
2. **30 个 standalone 模块各写一遍 argparse**（`--demo`/`--output`/`--job-manifest` 语义不一致，例如 `sim2real_pointcloud_video_pipeline.py:334` 强制 `--output`，`--demo` 单独跑会 exit 2），应收成 `demos/` 下共享 CLI。
3. **验证强度停留在「进程退出码 0」**：`threadsafe_checkpoint_load_gate` 的 4/28 失败说明退出码既可能假绿（3.1）也可能假红（3.2）。应同时断言不变量 + 墙钟阈值，并把超时参数化。

## 第 5 节：顶级工程师打磨一遍 —— 采纳 2 项

采纳 ①3.1 的 `pipefail` 修复（2 行、双向可验）；②把「本地无 `python` 别名怎么跑契约」写进本文档第 0 节（`PATH` shim 一行），补上 README 的缺口。其余列待办，不动功能代码。

## 待办 / 未做

1. `threadsafe_checkpoint_load_gate.py:262,267,272` 断言锚点与超时参数化（实测 4/28 flake，CI 会随机红）。
2. `scripts/run_offline_chaos_contract.sh` 补 exec 位（git `100644` vs `docker-compose.local-chaos.yml:92`、`k8s/chaos-lab/offline-chaos-contract.yaml:62` 直接执行）。
3. `resumable_generate_worker.py:100`、`topology_aware_update_plan.py:449,451` 闭包绑默认参（B023）。
4. 9 处 F841：`dynamic_nccl_update_plan_train.py:405`、`m3_mpc_eval.py:367`、`scripts/analyze_ht2_ht4.py:97`、`scripts/lerobot_to_windows.py:126`、`scripts/m3_live_demo.py:134`、`scripts/m3_vla_eval_dock.py:138`、`train_ac_vjepa_ddp.py:446`、`vjepa_backbone_smoke.py:152`；`scripts/make_structured_p2_data.py:62` B007；`shadow_degradation_rca.py:122` B008（默认参数里构造 `RCAThresholds`，共享可变默认值风险）。
5. `requirements.txt:9` pin `torch==2.5.1+cu121`，本机实测 `2.14.1+cu130`；`tests/` 目录只有一个文件，`pytest` 全仓跑法与 CI 的 `python -m unittest` 不一致。
6. 覆盖率门缺失（实测 66%），`ac_vjepa_core.py` 37% 是最大空洞。

未测量（明确写清，不猜）：GPU/DDP/NCCL 实机路径（共享机禁 GPU 重活）、`verify_all.ps1` 的 59 项（PowerShell，Linux 无）、`m3_mpc_eval.py` 真实数据评测（无数据）、`elastic_data_cursor_ledger` 多进程争用（需长跑）。

**一句话：最值得先做的是第 3.1 节的 `pipefail`——它已经修好，因为在这之前本仓的验收目标可以在一条检查都没跑的情况下返回 0。**

## 落地记录（本地 commit，未 push）

- 本地 commit：`cc71656`（`fix(ci): 离线契约脚本 fail-closed（bash + pipefail），并登记五问 full 级审计`）。
- 提交内容：`scripts/run_offline_chaos_contract.sh`（shebang `sh`→`bash`、`set -eu`→`set -euo pipefail`，共 2 行）、本报告；未动任何业务模块。
- 修后复跑原文（两向均实测）：
  ```
  $ env -i PATH=/usr/bin:/bin HOME=/tmp ARTIFACT_DIR=/tmp/fq/art4 bash scripts/run_offline_chaos_contract.sh; echo $?
  scripts/run_offline_chaos_contract.sh: line 8: python: command not found
  127                                             ← 修前同一命令返回 0 且 11/12 产物为空
  $ PATH=/tmp/fq/bin:$PATH ARTIFACT_DIR=/tmp/fq/art3 bash scripts/run_offline_chaos_contract.sh; echo $?
  0                                               ← 14 个产物全非空
  $ PATH=/tmp/fq/bin:$PATH make eval; echo $?
  0
  $ python3 -m pytest test_*.py tests/ -q
  19 passed in 4.81s
  ```
