# `if8-window` 第二版候选（`311dd1e` / `79f8d18`）离线复审意见

**审核对象**：`e0-rl-stack@79f8d18`（`docs/g0/if8-window-v2.md`、`docs/g0/if8-window-v2-manifest.json`）、候选源码与测试 `311dd1e`（`hpc/if8_window/*`、`tests/test_if8_window.py`、`tests/test_if8_evidence.py`、`tests/if8_fake_process.py`）、冻结训练 `62fefce`、`research notes (not in repo)`，对照前次评审 [if8-guard-candidate-review.md](file:///research notes (not in repo))（`45c1afd`）。  
**范围声明**：纯离线静态代码与文档核查，未接触 HPC、未试算或投递、未生成任何批准凭据、未改动工程代码、未在本地运行测试或训练。**本评审的任何正面意见均仅限于离线设计可接受性，不构成任何实投或调试资格。**

---

## 一、三层分立结论

| 层面 | 结论 | 界定与放行范围 |
|---|---|---|
| **1. 模拟层（`311dd1e` + `79f8d18`）** | **ACCEPTABLE / GO（无模拟层阻塞）** | 已逐项关闭 `45c1afd` 与 `if8-telemetry-revision.md` 指出的全部模拟层缺陷：独立设备读数流防零/防稀疏、512 行全量样本字段对齐 `62fefce` 支持盲选 50 组、真实经过时间的独立子进程+并发心跳监督、共享目录 `dev/ino/lstat` 防缓存/替换加固、以及账目和首次风险分层解除自锁死结。工程报告全套 200 项与独立脚本通过，双版归档清单（`311dd1e` 与原 `02ab9b4`）完整隔离不覆盖。 |
| **2. 真实适配层（可离线准备，须独立冻结重审）** | **可离线推进编码与本地全契约测试；当前仍缺实装适配** | 无模拟层阻塞后，工程端可在严格离线、主入口继续 `DENIED` 的前提下准备真实 Slurm 采集、受控 `if8_batch` 子进程封装与环境核验适配层（见第三节最小缺口与必过测试），完成并重打冻结清单包后再送审。 |
| **3. 实投条件（维持严格禁止）** | **BLOCKED（严禁投递）** | 除“真实适配版单独冻结过审”外，实投仍必须具备：(a) 当次现场零卡核查的 `sshare`（含保守 `TRESRunMins` 扣除）、无并发占用、课程/禁止性规则核查；(b) 10 分钟内 ≥2 个不同非排除冷启动 `RUNNING` 节点（≥1 个在 5 分钟内）及唯一 `--test-only`；(c) 主人全新书面签字明确承担 `32 min` 未知清理与 `18 min` 首次超时报废风险并授予单次提交权限。 |

---

## 二、四大核心专项核查

### 1. 零读数或稀疏采样 —— **已关闭（代码+测试严谨）**
- **结构化独立采集与防篡改**：`hpc/if8_window/telemetry.py#L15-L64` 定义 `Reading(seq, monotonic_ns, completed, used_mib, unit="MiB")`，逐行追加并 `flush + os.fsync` 到 `device.jsonl`（纳入 6 份 SHA-256 `OUTPUTS` 受控清单，`watch.py#L18-L20`）。
- **防空流、防跳过、防假峰值**：`Coverage.add`（`telemetry.py#L29-L41`）要求 `seq == count + 1`、`0 < monotonic_ns - last <= 5_000_000_000`（`GAP_NS=5s`）、`self.step <= completed <= self.step + 1` 且 `completed == len(trace.metrics)`、`unit == "MiB"`、`used_mib` 为 `1..36864` 正整数（排除了 `bool`/`0`/负数/`NaN`/`Inf`/`>36864`）。`Coverage.finish` 强校验 `self.step == 8` 且末条采样距 `end_ns <= 5s`。
- **终态独立重算闭环**：`watch.verify_outputs`（`watch.py#L24-L40`）先验文件非符号链接与全部 SHA-256，再调 `telemetry.replay`（`L99-L110`）独立重读 `device.jsonl`、`metrics.jsonl`、`reward_samples.jsonl` 与 `draft.json`，核对 `coverage.finish == result["device"]`、`draft["job_peak_mib"] == coverage.peak`，并独立校验每个优化步的 `peak_reserved_memory_bytes`（`0 < reserved <= 36864 * 2**20`）。如 `test_terminal_replay_even_if_hash_regenerated` 所示，即便手工改数据并重算文件哈希，缺失、稀疏、越界、跳步或伪峰值均会拒签。
- **物理边界**：如 `if8-window-v2.md` 如实注明，离散采样仍无法捕捉两次采样间隔内的亚秒瞬时峰值（由框架 `peak_reserved_memory_bytes` 辅助兜底）。

### 2. 盲审 512 到 50 —— **完全对齐 `62fefce` 写入契约**
- 逐行对照 `62fefce:cascade/train.py#L339-L347` 与 `311dd1e:tests/test_if8_window.py#L565-L569`、`telemetry.audit`（`L66-L97`）：
  - 正常模拟 `reward_samples.jsonl` 现已稳定写出 512 行完整字段：`exposure_id` (`0..511`)、`sample` (`i % 64`)、`group_id` (`i // 8`)、`step = rollout = first_exposure_step = i // 64 + 1`、`prompt_id`、`prompt`、`target`（合法 JSON 约束）、`reward`（`0/1`）、`completion`。
  - `telemetry.audit` 核验 64 个不重复 `prompt_id` 组（每组 8 条的 `(prompt_id, prompt, target)` 必须完全一致）、`metrics[index]["reward_sum"] == sum(part) > 0`、`reward_count == 64`、`groups` 顺序及 `exposure_ids`。
  - 研究端可脱离快速诊断 `audit50.jsonl`，直接基于全量 512 行从 64 个独立提示组中盲选 50 条复核；合成分数不作任何真实模型结论。

### 3. 跨进程时序与失联 —— **已补齐真经过时间与并发故障注入**
- **解除 `45c1afd` 冻结时钟盲区**：新增 `hpc/if8_window/journal.py`（`Publisher` / `JournalChild`）、`tests/if8_fake_process.py` 与 `test_real_elapsed_private_child`（`tests/test_if8_window.py#L791-L868`）。独立 Python 子进程基于高分辨率单调时间推进，8 步每步延时 `0.8 s`（总长 `> 6 s`），同时后台守护线程每 `0.25 s` `tick()`，主宿主进程在容器外循环 `Watch.supervise()` 持续核查租约（`GAP <= 5s`，覆及至少 3 个不同秒刻的 `training` 状态），并实测了 `revoke`、`no-heartbeat`、`die`（子进程异常退出码 23）、`storage`（租约篡改）与 `test_timeout_race_closes_late_handle`（`start()` 超时返回后仍安全清理迟到句柄）五类失联/故障分支，全部拒签且清除了待定/终态记录。
- **停机边界与共享目录加固**：
  - `policy.py#L13-L16` 将 `STOP_MARGIN` 由 `12 s` 提至 `16 s`（含 `5 s` 轮询空隙 + `TERM_GRACE=5 s` + `KILL_WAIT=1 s` + `1 s` 余量 = `STOP_TIMEOUT=7 s`，加 `1 s` 撤租 I/O、`SKEW=2 s` 与 `1 s` 余量），改善了此前仅 `1 s` 即 `SIGKILL` 过于粗暴的问题。
  - `guard.py#L74-L150`（`Store`）加入目录防符号链接与 `(st_dev, st_ino)` 锁定（`refresh`）、基于 `lstat("revoked")` 的双端复查（`active`）、并发替写检测（`os.samestat(path.lstat(), os.fstat(fd))` + `lease` 冲突重读），并在延迟 `put(..., replace=True)` 撞见已撤租时立即删掉迟到 `lease`。
- **仍未覆盖的真实跨节点范围**：Windows 本机测试因 `os.name != "posix"` 走的是无子孙单进程 `leaf()` 分支，Linux 容器下 `Group` 对 `Singularity -> torchrun -> vLLM` 多级进程组的 `os.killpg` 清理、`perf_counter_ns` 跨进程同节点一致性、以及真实 `/scratch` NFS 属性缓存均未获实证（须纳入适配后测试，并保留不可归零的物理边界说明）。

### 4. 账目与首次风险分层 —— **完全消除自锁死结，账本校验严密**
- **历史核账全量锁定**：`policy.records()`（`policy.py#L71-L85`）显式核对 `window-gpu.psv`、`window-account.txt` 与 `e0-attempts.csv` 全部 SHA-256，核准 61 条已分配记录（`7,269 s`）+ `118 s` + `136 s` = `7,523 s`（配置 `6,376 s` / E0 余 `10,477 s`），`preconditions` 用 `(limit - raw - outstanding) * 60` 保守扣除 `TRESRunMins 23` 得 `17,112 GPU-min` 与 15%/72,000 s 全局失败上限，完整兼容 `75924` 记录且不修改任何旧部署。
- **首次风险分层合法闭合**：`policy.py#L92-L150` 以 `course_reviewed`、`prohibition is False`、`independent_guard`、`share_checked` 锁定硬前置条件，同时将未知项拆入 `risks(e)`（记录 `timing_basis`、`cpu_reclaim_seconds=None` 及 `disclosed` 集合，如 `"early CPU loss"`, `"incomplete checkpoint"`, `"1800s exposure"`, `"unknown reclamation"`, `"unmeasured IF8"`）并将该披露对象 `"risk"` 永久写入 `pulse` 哈希链首环（`guard.py#L210-L214`、`watch.py#L213-L219`）。特别值得肯定的是 `policy.py#L127` 正确采用 `projected_seconds < WALL - BOOT_ALLOWANCE - STOP_MARGIN`（`< 934 s`），把约 `130 s` 配置占位直接纳入入批前核算，彻底解决了此前 `45c1afd` 指出的死锁及 `CONFIGURING` 吞噬 `1080 s` 的隐蔽风险。

---

## 三、真实适配最小缺口、离线可准备范围与现场前必过测试

模拟层已无阻塞。转向**真实适配**时，从 `311dd1e` 代码可见以下 5 项最小实装缺口（可在离线状态下编码与测试，**禁止触碰真实 Slurm/HPC、禁止解锁主入口**）：

1. **`replay.py` 对真实 Slurm `.batch` 行与失败终态的兼容缺口（实测高频踩坑点）**：
   - `replay.py#L85-L123` (`allocations`) 目前要求 `.batch` 行自带完整 `owner/acct/part/label/submit` 且 `utc(step[11]) <= previous_end`（父行 `End`），且 `L103` 仅接受 `state in ("REQUEUED", "COMPLETED")`。而 `window-account.txt` 实录明确显示：真实 `sacct -D` 的 `.batch` 行父列常为空、`.batch` 退出时间在取消/异常时经常比父行晚 `1 s`（如 `74389.batch`/`74807.batch`/`74903.batch`/`75804.batch`），且真实故障批也会产出 `FAILED`/`NODE_FAIL`/`OUT_OF_MEMORY`/`CANCELLED` 行。真实适配须由采集归一化器按可信 `DBIndex` 关联补全 `.batch` 属性、明确允许 `<= SKEW` 步末余量（对 `COMPLETED` 严核），并在核账路径妥善处理 `0 s` 折叠行与非 `COMPLETED` 终态；同时对照真实 `scontrol show job -o` 实串格式核对 `replay.job#L77-L78` 的 `ReqTRES`（确认 `gres/gpu=<n>` 与 `gres/gpu:a100=<n>` 写法）。
2. **`if8_batch` 真实子进程驱动对接（打通 `package.py` 与 `telemetry.py`）**：
   - `package.py` 目前剔除了 `62fefce:hpc/if8_batch.py` 的旧 `main()` 驱动，且 `payload.py` 仅允许 `backend.simulated is True`。真实适配须提供受外层 `Watch` + `JournalChild` 驱动的真实执行包装器（容器外组监视 + 容器内 `if8_batch` 启动 `torchrun ... -m cascade.train`），让其：(a) 逐阶段写 `Publisher` 进度文件（含真实组内 `PID` 校验）；(b) `nvidia-smi` 轮询设硬超时 **`<= 3 s`**（严格低于 `GAP_NS = 5 s`，防止阻塞触发误拒）并与 `trace.update()` 同步记录 `Reading`；(c) **按 `if8-window-v2.md` 承诺在每次设备采样同时复检共享 `lease` 与 `revoked`**，超期立即终止 `torchrun` 并拒写 `draft.json`。
3. **独立 Slurm CLI 适配器与守护进程接入**：
   - 为 `Guard` 编写带进程超时的只读采集器与 `cancel_if_same` 执行器（强制 `TZ=UTC`、`--parsable` 单行 ID 校验、不暴露凭据、全链路仅识别 `IF8w-{cpu.jid}-{t0}` 身份），主入口仍保留显式门禁开关以拒绝未授权调用。
4. **POSIX / Singularity 进程树清理与外部工件哈希锁定**：
   - 验证 `hpc/container.sh` 启动真实/类真实多进程组时，`SIGTERM -> SIGKILL`（`Group.stop`）能覆盖后代进程而不产生孤儿工作进程；并对容器 SIF 镜像、overlay、数据集 `hpc/data.sha256` 与 `Qwen3-1.7B` 快照补齐入批前只读指纹校验入口。
5. **新适配冻结清单与二次审核**：
   - 保持 `87f2e8b`/`02ab9b4` 与 `311dd1e` 原归档完全不动，将真实适配版另建提交与整包 SHA-256 清单。

### 进入现场前必须离线通过的测试
1. **既有全量 + 研究端外部回归**：保留 200 项仓库测试及外部 `check_if8_telemetry.py`（`df8f19d3...`）全部通过。
2. **真实格式 Slurm 输出回放测试**：使用脱敏后的 `window-account.txt`/`window-gpu.psv`/`if8-terminal.txt` 样式原始输出（含空字段 `.batch`、`.batch End +1 s`、折叠 `0 s` 尝试、`FAILED`/`CANCELLED by 0`、混合 `TZ=UTC`/偏移、`sbatch` 返回丢失场景）测试采集与 `replay` 适配器，确认不漏计、不误拒正常终态、不错杀他号。
3. **POSIX / 多级子进程组与阻塞 I/O 测试**：在真实子进程（含至少一层工作子进程/模拟会话首领）下实测 `Group.stop()` 完整回收后代、运行中撤租、`nvidia-smi` 单次耗时 `> 5 s` 触发 `GAP_NS` 拒签、`torchrun` 启动/写盘挂死被 `STOP_TIMEOUT` 截停与拒绝补签 `draft.json`。
4. **可重现冻结包复核**：新适配冻结包二次构建逐字节一致，且主入口在无实卡授权开关时仍严格拒绝执行并返回非零退出码。
