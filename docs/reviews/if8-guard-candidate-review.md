# `if8-window` 候选实现与 `docs/g0/if8-window.md` 独立离线复审

**评审对象**：`e0-rl-stack@87f2e8b`（`docs/g0/if8-window.md`、`docs/g0/if8-window-manifest.json`、`docs/g0/window-account.txt`）、守护候选 `02ab9b4`（`hpc/if8_window/*`、`tests/test_if8_window.py`）、冻结训练 `62fefce`、`research notes (not in repo)` 及前次评审 [if8-after-75821-review.md](file:///research notes (not in repo))（`470f05a`）。  
**范围声明**：纯离线只读评审，未连 HPC、未开会话、未试算或提交、未运行训练、未改动工程；**本次没有任何新投递授权**。

---

## 一、分轨道结论与最小必要修订

| 评估对象 | 结论 | 核心判断与放行前提 |
|---|---|---|
| **1. 模拟实现（`02ab9b4` 状态机/核账/打包 + `87f2e8b`）** | **GO（状态机闭环成立；附门禁与测试小修）** | 已实质性修复 `470f05a` 指出的全部结构性缺陷（CPU 锚点 `t0`、`CLEAN=300`/`TERMINAL_MARGIN=30`、持锁后非 `PENDING` `cancel_if_same`、双向租约+链式校验、`draft.json` 降级与 `61` 行/`7,523 s` 账本同步）。但 `policy.py#L108-L110` 把 `policy_known` 与 `IF8` 上界写成事前硬阻断，且 `test_if8_window.py` 在 8 步阶段冻结了模拟时钟；须作两项小修以免卡死未来适配。 |
| **2. 未来真实适配（Slurm CLI + `/scratch` + 容器进程）** | **REVISE（尚未编写，必须先实现、测试并重打包）** | `02ab9b4` 有意通过 `__main__.py`/`payload.py` 锁定模拟口。未来真实适配须实现真实的进程外 `Child` 期刊 IPC、Slurm `TZ=UTC` 与 `sacct/scontrol` 适配层、`/scratch` NFS 缓存一致性校验、独立容器/镜像/权重源校验，并重新通过冻结清单封包后再次送审。 |
| **3. 实投（当前及未来下一次实卡 `IF8` 申请）** | **REVISE（本次严禁投递；未来待三条件齐备）** | 当前仍无真实 `IF8` 步时、未知 `CANCELLED by 0` 机制与 `TRESRunMins 23` 尚未从学校侧查明。未来实投须同时满足：(1) 真实适配冻结版通过再审；(2) 当次实时队列/余额/两个 10 分钟内（至少一个 5 分钟内）冷启动节点与唯一 `--test-only` 过关；(3) 主人明确书面签字承担“已知不可消除风险”（见第四节）并授予全新单次提交许可。 |

---

## 二、五大核心技术点逐项审计

### 1. 是否会在失联后误签验收？—— **极强防护，未发现可绕过 `reconcile` 的验收漏洞，但有 2 处底层边界**
- **已验证有效的闭环**：
  - `Guard.abort()`（`guard.py#L206-L220`）先创建不可逆 `revoked` 标记再删 `lease`；`Store.read()`（`guard.py#L97-L110`）在读前后两次 `stat("revoked")`，避免并发读到撤销前心跳。
  - `Watch.claim()` 在 `02ab9b4`（`watch.py#L108-L115`）补齐了写 `batch` 后二次 `inspect` 失败时主动 `revoke()`；`Watch.supervise()`（`watch.py#L142-L149`）在 `finally` 中先 `child.stop` 再 `store.revoke()`，防止 `pending` 迟写被追认。
  - `package.py#L44-L47` 将 `if8_batch.py` 末尾的 `if8.json` 降级为 `draft.json` 并移除旧 `main()`；最终验收函数 `watch.reconcile()`（`watch.py#L164-L223`）同时要求 CPU 与 GPU **双方均 `COMPLETED`**、完整无缺的 `pulse-1..seq` 哈希链、`batch` 到 `pending` 全程覆有健康 `RUNNING` 租期及 5 份输出 + 8 个检查点文件 SHA-256 一致，且只返回内存字典不写放行凭证。**失联后不可能通过 `reconcile` 误签。**
- **发现的具体实现细节风险**：
  1. **`Store.put(..., replace=True)` + `bounded()` 超时并发小缝隙（`guard.py#L25-L42, L82-L95`）**：`bounded()` 超时只放弃等待，后台守护线程仍可能晚于 `abort()` 才执行 `tmp.replace(final)` 重建 `lease`；虽因 `revoked` 存在而仍被 `Store.read` 拒绝，但在真 NFS 客户端元数据缓存（lookup/dir cache）下仍有短暂污染风控视图的风险。
  2. **`Group.stop()` 对真实训练的宽限过短（`watch.py#L51-L62, L145`）**：`SIGTERM` 后仅等 `1 s` 即发 `SIGKILL`，接 `wait(timeout=1)` 且外层 `bounded` 限 `3 s`。真实 `torchrun` + `vLLM` 几乎必被 `SIGKILL`，导致异常终止时无法保留完整尾行诊断；且若驱动/D-state 挂死超过 `1 s`，`wait(timeout=1)` 仍会抛超时。

### 2. 重排或计费漏项？—— **严格防漏计（偏保守停机），但对“0 秒折叠历史行”敏感**
- `policy.ledger()`（`policy.py#L42-L66`）已用排序+整表 SHA-256（`GPU_DIGEST`）固定 `75924` 拉取的 79 行（61 个已分配父记录、`7,269 s`，加 `118 s` 修正与 `136 s` 监控余量 = `7,523 s` / 配置 `6,376 s` / E0 余 `10,477 s`）并核验两对前序作业终态；`policy.preconditions()` 要求 `(limit - raw - outstanding) * 60`（即把未明 `TRESRunMins 23` 作为 `outstanding` 预先扣除，得 `17,112 GPU-min`）且校验 `FAILED + RESERVE <= min(72000, free * 15 // 100)`。
- `Guard.account()`（`guard.py#L222-L251`）与 `reconcile()`（`watch.py#L174-L184`）按 `(restart, DBIndex)` 去重，只计前序 `0..gpu.restart-1` 失败尝试（取 `sacct` 与 `CONFIGURING` 观测极大值 + 监控跃迁补偿），入批后遇重启即止，终态按 `gpu.end - gpu.start` 计入胜利轮 `CONFIGURING` 耗时，并在 `Guard.account` 用 `charge + WALL + (HARD - WORK) + STOP_MARGIN < RESERVE`（即前序配置上限 `< 618 s`）封顶。**无漏计项。**
- **边界敏感点**：`guard.py#L238-L240` 在 `sacct` 将某次短暂重排折叠为 `0 s`（类似 `74419`）且 `2 s` 轮询或 `ConnectionError` 未捕获 `CONFIGURING` 时，会因 `observed == 0` 触发 `Refused("Unpriced attempt")` 停机；这虽安全防漏计，但在真实 Slurm 偶发折叠行时会带来偏敏感的拒跑中断。

### 3. 截止越界？—— **时间算术闭合，但“`WALL=1080` 内含 `CONFIGURING`”进一步收紧可用步时**
- `t0` 锚定（`CPU_MAX=1920`, `HARD=1590`, `CLEAN=300`, `TERMINAL_MARGIN=30`）保证了守护合法跑至 `t0 + 1860 s`，在 `HARD` 后仍有 `270 s`（`4.5 min`）清理余量；`binding()` 强校验 `gpu.deadline == t0 + 1590` 与 `WALL=1080`，使 Slurm 允许最迟启动点（`t0 + 510`）严格晚于守护预估停批点（`LATEST_CONFIG=278` / `ENTRY=420`），不会出现“470f05a 指出的 27m+3m 无缓冲死结”。
- **必须注意的隐蔽压缩效应（`guard.py#L305-L309`）**：Slurm 的 `StartTime`（`gpu.start`）从进入 **`CONFIGURING`（含冷启动）** 开始计，`gpu.end = gpu.start + 1080`。按 `75821` 平均配置时长约 `100–130 s`，节点真正变成 `RUNNING` 并触发 `Watch.claim()` 时，距 `gpu.end` **实际仅余 `~950 s`（`15.8 min`）**。而 `guard.py#L309` 与 `watch.py#L99` 检查 `t + timing_upper_seconds + 12 < min(t0 + 1500, gpu.end)`：若冷启动 `128 s`，只要填入 `timing_upper_seconds >= 940 s`，**即使健康入批也会在 `claim()` 当场被自身门禁击杀**！（`policy.py#L110` 只卡 `< 1068`，并未把预估 `CONFIGURING` 扣除提示清楚。）

### 4. 身份错配？—— **校验严谨，无已知误杀途径**
- `Job.identity()`（`policy.py#L140-L141`）绑定 `(jid, user, account, partition, name, original or submit)` 6 元组，`name` 绑死为 `IF8w-{cpu.jid}-{t0}`，`Guard.bind()` 在设定 `self.identity` 前已全项验证 `jid > cpu.jid` 与时间窗，`Guard.abort()` 在 `cancel_if_same` 前必再 `lookup` 复核完整 `identity`，`if8-window-v1.once` 独占锁且败者不触碰胜者锁。唯一边界是 `sbatch` 响应丢失致 `self.identity is None` 时，守护按安全原则**不发猜号取消**（且因缺 `bound` 文件，批若意外跑起也会在 `Watch.claim()` 立即拒入）。

### 5. 测试是否只覆盖替身？—— **是，117 项全部基于替身与静态模拟，未验证真并发/真子进程/真环境**
经核对 `02ab9b4:tests/test_if8_window.py`（其中 88 项新测试）：
- **全替身事实**：调度器是内存对象 `Rig`（`L38-L100`）；子进程是人工迭代器 `Child`（`L103-L120`）；`Clock`、信号、`os.killpg`、`Store` I/O 错误均靠 `monkeypatch`/`Mock`；`LocalPayload`（`L510-L560`）将 `batch.preflight` 打桩为 `"pinned"`，写入假 `b"fixture"` 检查点与 8 行合成 `metric()`，**未运行 `cascade.train`、`torchrun`、`vLLM`、`nvidia-smi` 或 `if8_batch` 真实 `subprocess.Popen`**。
- **核心盲区——同步冻结时钟掩盖了并发监控路径**：在 `test_requeue_then_eight_steps_dual_terminal`（`L562-L610`）中，`payload.exercise(...)` 整个 8 步流程在 `child.progress()` 第 3 次调用内同步完成，**期间模拟时钟 `r.t` 完全静止、外部 `Watch.supervise()` 并未每 2 秒苏醒推进心跳检验，而 `payload.py#L39-L42` 训练循环内自身也从不调用 `probe.inspect()`**。此外，真 Slurm 返回无时区本地时间字符串（如 `window-account.txt` 样式）时的 `TZ=UTC` 强转换与 `/scratch` NFS 属性/目录缓存（`acdirmin`/`lookupcache`）行为在单机本地无法测到。

---

## 三、对“未知回收机制 / TRESRunMins / 无实卡 IF8 步时”的三分法界定（消除首次 IF8 死锁）

**关键抓手**：`02ab9b4:hpc/if8_window/policy.py#L108-L110` 与 `87f2e8b:docs/g0/if8-window.md` 末节把 **`e.policy_known is True`** 和 **`e.timing_upper_seconds < 1068`** 写成了 **投递前必须通过的代码门禁**。而事实上，“`v2 IF8` 8 步耗时上界”只有真正跑过 `IF8` 才能测出；把“需要 `IF8` 才能取得的实测”设为首次 `IF8` 前提，加上可能本无公开规则可查的 `policy_known`，会构成**永远无法通过的死锁**：

| 事项 | 1. 可通过代码或现有记录解决的条件 | 2. 必须取得现场/外部证据的条件 | 3. 仅能控制、不可消除的风险（不得伪装成前提门禁） |
|---|---|---|---|
| **未知 CPU 取消机制**（5 次 `CANCELLED by 0`，`32m54s–40m39s`） | 将 CPU 守护硬上限定为 `<= 32 min`、双向租约 fail-closed、非双 `COMPLETED` 一律拒绝验收（已由 `policy`/`watch` 解决）。 | 查证课程说明/官方公告或助教答复确认是否存在硬回收规则（注意：若校方未公开，则属于“查证动作本身要留记录，但**不能假定一定能查出明文才算解锁**”）。 | 32 分钟窗口仍可能因未知原因提前中断；只能控制单次损耗与拒签，无法证明一定活满 32 分钟。 |
| **`TRESRunMins 23`** | `policy.py#L105-L107` 已通过 `(limit - raw - outstanding) * 60` 从账户余量中保守扣除，扣后仍剩 `17,112 GPU-min`，远够覆盖 `30 min` 预留（代码算账已解决安全边际）。 | 仅须在未来提交前实时复核 `sshare` 与个人队列，确认无异常暴增、无未结 GPU 作业（并顺查 `75924` 终态未卡死占用），不以“完全解释 23 的集群内部含义”作为阻塞卡点。 | 账号后台未明记账延迟可能带来十几至数十分钟级的名义误差（与本次 30 分钟测试相比有百倍以上安全余量）。 |
| **没有实卡 `IF8` 步时**（仅 `74165` `v1 MATH` 参照 `65.53 s`/新步、`74989` 仅 `88 s` 至崩） | 使用现有 `74165`（外包 `~115.67 s`、2 倍步时敏感到 `1,164 s > 1080 s`）写清**事前敏感性风险边界**；将 `1080 s` 内含 `CONFIGURING` 后的实际净壁钟预算与单次 `1,800 s` 最大止损写成公开风险说明。 | 未来投递前必取的现场证据仅限：**当次 2 个非排除节点 10 分钟内（≥1 个 5 分钟内）真实冷启动 `RUNNING` 与 1 次 `--test-only`**；而 `v2 IF8` **真步时、`43cb9a2` CUDA 过关、50 样本与峰值显存**属于 **首次 `IF8` 自己产出的现场证据**，**绝不能反设为首次 `IF8` 前提**。 | 首次 `18 min` 有可能在第 6–8 步触及 `t0+1500` 或 `gpu.end-12` 而未产出 `checkpoint-8` 报废（或须主人预先决策：接受一次至多 30 GPU-min 的超时止损测试，或另行特批先跑极短 2 步计时再投 8 步）。 |

---

## 四、最小必要修订清单

1. **解除 `policy.py#L108-L110` 首次 `IF8` 自锁门禁（模拟与未来适配通用）**：
   - 将 `preconditions()` 拆为两层：硬条件保留账本连续性、账户无未结卡、`(limit - raw - outstanding)` 充足、冷启动双节点验证与历史坏节点排除；将 `timing_upper_seconds` 与 `policy_known` 改为 **显式记录“未查明/未实测的风险声明标志 + 需主人书面放行”**，**不可**把尚未发生的首次 `IF8` 实测上界设为首次 `IF8` 的放行前提；同时注明因 `gpu.end` 含 `CONFIGURING` 开销，`1080 s` 下真实入批后剩余仅约 `950 s`。
2. **补齐同步时钟掩盖的并发与阻塞安全细节（面向未来适配与测试）**：
   - 在 `tests/test_if8_window.py` 增加 **“训练执行期间时钟持续前进 + `Watch.supervise()` 按 `<= 5 s` 真正步进并遭遇中途撤租”** 的独立并发/异步测试，而不再把 `payload.exercise` 缩在零流逝时刻的单次同步调用里。
   - 在未来真实适配中：用 **跨进程独立进度期刊文件 + 外层 `Watch.supervise` `2 s` 循环** 承载 `if8_batch` 真实 `Popen`（并在 `if8_batch` 启动前/退出前核对不可伪造的守护租约），把 `Group.stop()` `SIGTERM` 后等 `1 s` 扩至适配 `STOP_MARGIN`（如 `5–6 s` 后再 `SIGKILL`），对 `/scratch` NFS 读写加入避免缓存污染的做法（父目录 `stat`/新打开读文件与 `revoked` 检测），并在 Slurm 采集器强制 `TZ=UTC` 后再解析 ISO 时间，全部完成并重打冻结清单包后再送审核。
3. **重申实投解锁边界**：
   - 保持 `e0-rl-stack` 与旧目录不变；仅在真实适配过审、当次实时队列/余额/冷启动达标、且主人书面确认接受 `32 min` 清理与 `18 min` 超时止损风险后，方可考虑单一授权提交；且该 `IF8` 通过后仍不替代 `plan-v2.1-74989-review.md` 中 `P1` 前的全部 GPU 门禁（`S1` 合并与 `+5`、`k=8` `MATH` 双波、全量过滤产率、双域 KL 基准与独立四阶段 `B0`）。
