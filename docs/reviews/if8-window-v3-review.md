# `if8-window` 第三版接口（`8d23297` / `57e5990`）独立离线核查

**核查对象**：`e0-rl-stack@57e5990`（`docs/g0/if8-window-v3.md`、`docs/g0/if8-window-v3-manifest.json`）、接口候选 `8d23297`（`collector.py`、`accounting.py`、`runtime.py`、`artifacts.py`、`watch.py`、`guard.py`、`policy.py`、`replay.py`、`package.py`、`payload.py`、`tests/test_if8_interfaces.py`、`tests/if8_fake_process.py`、`tests/if8_group.pl`、`tests/test_if8_window.py`），对照 [if8-window-v2-review.md](file:///research notes (not in repo))（`4db3768` 第三节）与 `research notes (not in repo)`。  
**范围声明**：纯离线静态代码与清单核查；未连 HPC、未开会话、未试算或投递、未发信、未改工程、未生成授权、未运行测试或实际训练。

---

## 一、完成本阶段的最小结论（停止继续空转模拟）

| 评估维度 | 结论 | 核心说明 |
|---|---|---|
| **离线接口与契约包（`8d23297` + `57e5990`）** | **ACCEPTABLE / 模拟验证可在此收口（不再扩展重复模拟轮次）** | `4db3768` 第三节及研究端新指出的“唯一 0-GPU portal 并存”“`CONFIGURING -> RUNNING` 4 秒同步等待”“`sacct -D` 父子 `DBIndex` 缺失字段与 +1s 结束容差”“3s 设备超时 / 5s 空洞 / MSYS POSIX 进程组清理”“`staged-draft.json` 与外部指纹契约”均已写清并纳入 42 文件可复现清单（`if8-window-8d23297.tar`, `dfb92ddc...`），旧版 `02ab9b4` 与 `311dd1e` 原样可重现，5 个主入口实测 `DENIED` 退出码 `1`。继续堆模拟轮次边际收益为零。 |
| **真实执行与传输层（`LIVE TRANSPORT`）** | **PENDING REAL IMPLEMENTATION（保留少数可复现接口细节，待将来真正接入执行传输与容器包装时一次性修完并重审）** | 本阶段故意留空真实 Slurm CLI 传输、`torchrun` 真异步子进程及真实 `/scratch` + Singularity 容器集成。下一次只有确定迈向实盘适配编码时，才须一次性修复第二节指出的具体代码边界并补齐真传输层打包，送交一次冻结前复审即可。 |
| **实投许可（LIVE SUBMISSION）** | **BLOCKED（严禁）** | 本轮无投递授权；只有当真实适配版重审通过、第二节所列“只有新授权后才可核实的现场条件”全部取证合格，并获主人全新书面单次放行后才可推进。 |

---

## 二、四大板块实际覆盖核查

### 1. 队列并存与心跳同步竞态
- **预登记 0-GPU portal 并存（明确认可偏好）**：`collector.py#L76-L95` 不按分区/账号预过滤 `squeue -u`，强制保留完整队列原文并一次性消费 `witness`（`Guard.prepare` 消费并写进 `"risk"` 脉冲链）。`policy.py#L118-L137` (`queue_proof`) 允许独守或“守护 + 至多一个预登记 `ood-jupyter`”（严格校验本人、课程账号、`n2c48m24`、单节点、0 GPU、无重启、`RUNNING`、原提交时刻匹配且 `int(jid) < int(cpu_id)`）。**工程端选择短暂并存而非提前强关入口是合理的**：既保持了核账与清理可见性，又避免了“先关 Jupyter 与窗口抢占”引入的时间竞态。
- **`CONFIGURING -> RUNNING` 心跳同步**：`watch.py#L18, L81-L140, L216-L255` 在原 `batch` 锁前加一次性 `"admission"` 锁，遇 `lease.phase == "CONFIGURING"` 允许每 `SYNC_POLL = 0.25 s` 重读（最长达 `SYNC = 4 s`），仅读取不续签，确认转为 `RUNNING` 后方原子写 `batch` 并放行 `child.start()`；失败即 `revoke()` 且不可重复入批。`test_sync_first_running_once` 覆盖 `0/2/3.75 s` 延迟，`test_sync_never_starts_child_on_fault` 覆盖超时/迟到/错身份/重启/撤租/篡改/到期 10 类故障，拒绝后无 `batch`、无 `child.start`。

### 2. 父子对账与 DBIndex
- `accounting.py#L8-L171` 与 `collector.py#L97-L141`：严格区分 11 列历史归档与 16 列现行绑定查询；按 `DBIndex` 将父行与 `.batch`/`.extern` 关联，允许步骤行空身份字段及 `b <= last + SKEW`（`+2 s`）退场延迟，费用仅计分配父行，重复同记录去重；将“未分配 0 秒 (`unallocated`)”“无 batch 证据 (`no-batch-evidence`)”“折叠 0 秒已分配 (`unpriced`)”“失败批 (`FAILED`/`NODE_FAIL`/`OUT_OF_MEMORY`/`CANCELLED`)”全部纳入审计并严禁当作完成，同时检查当前 `restart` 之前全部历史必须settled（`earlier`）且只有父与 `.batch` 同为 `COMPLETED` + `0:0` 方可过关（`completed`）。`test_history_separate_step_tables` 亦直接验证了真实 `window-account.txt` 9 组历史父子配对（仅 `74986` 为成功条件）。

### 3. 设备采样与进程组
- `runtime.py#L13-L131`：设定 `DEVICE_TIMEOUT = 3 s < GAP_NS = 5 s`，`mib` 仅收 `1..36864` 整型帧；`ContainerDriver.observe` 在每次采样前后均调 `gate()` 重检租约与 `revoked`。`tests/if8_fake_process.py` 实测独立子进程下的 `5.3 s` 设备阻塞（3 s 截停）、`5.1 s` 观测空洞（触发间隔拒绝）、`startup`/`interrupt`/`writing` 挂起清理与中止时删 `draft.json` 保护；冻结封存已按 `package.py#L58-L63` 降级写 `staged-draft.json`。
- `tests/if8_group.pl` + `test_real_group_stop_via_local_posix`（`tests/test_if8_interfaces.py#L226-L268`）：借助本机 MSYS Perl `5.38.2` 真实运行了私有 `setsid()` 首领与子进程均忽略 `SIGTERM`、先发 `TERM` 等 `TERM_GRACE=5 s` 后发 `KILL` 杀整组并回收首领与工作进程的边界，清理严格落在 `STOP_TIMEOUT=7 s`（总 `STOP_MARGIN=16 s`）内。实际覆盖明确止步于本机 MSYS POSIX，**未**测 Linux 内核、Singularity、Slurm cgroup 或驱动 D-state。

### 4. 运行与外部工件核验
- `artifacts.py#L12-L67`（`file_digest`, `snapshot`, `inspect`）：纯只读校验不可变的扩展代码树、`image`/`overlay` 指纹、`hpc/data.sha256`、`cascade/qwen3.json` 指定的 `Qwen/Qwen3-1.7B` snapshot 成员与 `blobs` 路径约束（防符号链接与读中替换 `samestat + size + mtime_ns`），由 `test_external_only_on_synthetic_assets` 用人工微型文件验证。外部真实镜像/overlay/模型本身并未入包、也未连集群测 I/O 耗时。

---

## 三、明确区分：“可复现的代码问题” vs “仅新授权后才能核实的现场条件”

### A. 当前可直接在本地代码/复审中确认并应在后续适配时一并解决的问题（不需新增纯模拟轮次）

1. **`journal.py#L61` 容器内外 PID 绑定冲突（必改点，`v3.md` 已坦承）**：`JournalChild.progress()` 硬校验 `data["pid"] == self.group.leader.pid`。真实容器化运行 `bash hpc/container.sh ... singularity exec ... python` 时，只要外层 `bash`/Singularity 进程未用连续 `exec` 保同一 PID 或启用了 PID 命名空间，内层 `Publisher` 获取的 `os.getpid()` 必与外层 `leader.pid` 不一致而立即被误杀；真实适配时须实测容器 `exec` 链路或改为由共享私密目录中的不可伪造会话凭证/组内身份替代硬比单一 PID。
2. **`runtime.py` (`ContainerDriver`) 缺真异步采样主循环与 `staged-draft.json -> draft.json` 实装衔接**：当前 `runtime.py` 每次 `observe(seq)` 随 `producer.training(args)` 的步迭代器同步运行（`trace.update()` 甚至在 `observe` 与 `payload.py` 中各调一次），真实 `torchrun` 每步需 ~`65–115 s` 而设备采集须 `<= 5 s`（如 1–2 Hz），因此未来真实适配器不能靠替换 `FixtureIO` 了事，必须在 `ContainerDriver`/子进程封装中实现**独立于步长产出的并发 `nvidia-smi`+租约轮询线程或主环**，并补全 `staged-draft.json` 验租后原子改名 `draft.json` 的真实收尾路径。
3. **跨节点时差与真实 Slurm 格式的 3 个过严解析点（仅引发偏保守的误拒，不会漏检）**：
   - `replay.py#L82` 对 `scontrol` 解析使用 `int(values["NumNodes"])`：真实 Slurm 在作业尚处于 `PENDING` 时常输出 `NumNodes=1-1`，会触发 `ValueError` 而非 `Refused` 中断守护；应兼容 `1` 与 `1-1`（或提取节点范围校验均为 `1`）。
   - `policy.py#L135` (`queue_proof`) 与 `policy.Window.ready`（`policy.py#L204-L242`）校验 `j.start <= now` / `self.t0 <= now` 时未计入跨节点时钟漂移 `SKEW = 2 s`，若控制节点比计算节点快 1–2 秒，`Guard` 首拍即可能误判失效。
   - `watch.py#L124-L135` + `collector.py` 紧临界：`Guard` 在 `requeue` 后的 `snapshot()` 需顺序执行最多 3 次 0.8s 读（`2.4 s`）加上 `TICK = 2 s` 接近 `SYNC = 4 s`；且 `watch.py#L131` 循环刚读到 `RUNNING` 后，`L132` 再次 `inspect()` 若恰跨过 `4.0 s` 会误拒已拿到 `RUNNING` 租约的合法首轮。
4. **`artifacts.inspect` 耗时定位规则**：对数 GB 级 `.sif`/`.ext3`/模型权重做完整 `file_digest` 在 `/scratch` 上可能耗去数十秒至数分钟，必须在真实适配中强约束**仅在短窗口（CPU `t0` 与 `DEFER`）启动前**完成完整核验，切勿放进 `9+18` 分钟窗口内。

### B. 只有获得新授权后才能核实的现场条件（本地永远无法凭模拟证实）

1. **真实 Slurm 控制面与传输实串**：NYU `c12m85-a100-1`/`n2c48m24` 上实时的 `squeue` / `scontrol show job -o`（尤其是 `NumNodes`、`ReqTRES`/`AllocTRES`、`SubmitTime`、`EligibleTime`、`Deadline`）/ `sacct -D`（`.batch`/`.extern` 实字段与 `0 s` 折叠出现时机）/ `sshare`（与 `TRESRunMins` 当次数值）实际返回及调度器响应延迟（是否稳定低于 `0.8 s` 超时）。
2. **真实 Linux / Singularity / Slurm 容器与进程组行为**：`hpc/container.sh` 启动后容器进程是否留在同一 POSIX session/PGID 下、有无 `--pid` 隔离、`SIGTERM -> SIGKILL` 对后代 `torchrun`/`vLLM` GPU 进程的真实清理效力、真实 `/scratch` NFS 属性与目录缓存滞后时间。
3. **真实环境工件基线**：现场可用 `.sif` 镜像、overlay 的独立基线哈希及只读挂载状态，以及 `Qwen3-1.7B` 与数据集在 `/scratch` 上的真实比对通过。
4. **当次实时准入与首次 `IF8` 实卡指标**：当次无多余占位/无禁止性课程规则冲突、`sshare` 真实可用余额、10 分钟内至少两个非排除节点冷启 `RUNNING`（≥1 个 5 分钟内）与唯一 `--test-only`、以及首次 `IF8` 才会产出的 `43cb9a2` CUDA 过关、真实步时、36,864 MiB 显存余量与 50 样本盲审结果。

---

## 四、下步最小路径（不增设多余模拟轮次）

1. **当前离线模拟与接口契约（`8d23297`/`57e5990`）正式结项认可**，不再要求为纯替身框架做第四版模拟迭代。
2. 当主人决策进入真实适配开发时，工程端只围绕 **“真实 Slurm 传输 + 真容器/异步 `if8_batch` 驱动 + 上述第 1–3 项接口微调（`journal` 跨 PID、`1 Hz` 并发采样、`staged-draft->draft` 实改名、`NumNodes=1-1` 与 `SKEW` 容差）”** 一次性提交可冻结真适配包并经 Google 复审。
3. 未经真实适配版冻结核准、当次现场零卡核验完成及主人明确书面单次放行，任何投递、试算或连接 HPC 均维持禁止；且首次 `IF8` 即使未来成功，仍不替代前序审核要求的 `P1` 前全部 `S1` 合并与 `k=8 MATH` 门槛。
