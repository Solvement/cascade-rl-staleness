# `if8-native` 源码候选（`dad3bf9` / `58272bf` / `45f868a`）独立只读复审

**审核对象**：`e0-rl-stack@45f868a`（`docs/g0/if8-native.md`、`docs/g0/if8-native-manifest.json`）、源码实现 `dad3bf9` / `58272bf`（47 文件包 `7ca795e2...`），对照 [if8-window-v3-review.md](file:///research notes (not in repo))（`d3e6113` 第三、四节）与 `research notes (not in repo)`。  
**范围声明**：纯本地 Git 与文档静态复审；未连 HPC、OOD、真实工件、设备或模型，未试算、未申请、未运行实际训练或测试，未改动工程、未创建自动化、未推送。**本审核不授予任何实投许可。**

---

## 一、总体结论（离线源码接口收口，带 3 处可局部定点的结构缺口；不新增纯模拟回合）

| 评估对象 | 结论 | 核心说明 |
|---|---|---|
| **1. `58272bf`/`45f868a` 源码架构与测试闭环** | **离线纯模拟部分不再加回合；真实启用前须先修 2 处架构硬冲突** | 在读取隔离、`NumNodes=1/1-1` 与 `SKEW`、`SYNC=4s` 首次 `RUNNING` 二次重验、`SCM_CREDENTIALS + NSpid + tick` 内核态进程组证明、1 Hz 单调网格采集及 `staged-draft -> draft -> peer_chain -> reconcile_native` 证据链上均大幅推进且严密，工程方报告全套 337 项（含 58 项 `test_if8_native.py`）与外部 `check_if8_telemetry.py` 均通过，9 个入口全 `DENIED`，旧版 3 套归档完整可重现。**但**在启用可信站点前存在可直接在本地代码证实的硬冲突：**(1) `inventory.py` 容器内无法 `stat` 宿主机外置 `.sif`/`.overlay` 与跨 namespace `st_dev`；(2) `before_window` 禁用 `SLURM_*` 与唯一 0-GPU `ood-jupyter` 入口互斥；(3) `cascade/provenance.py` 替换改变了 `model_fingerprint(None)` 及子进程调用约定。** |
| **2. 现场实投许可** | **BLOCKED（不给实投许可）** | 上述真实启用机制（受控站点清单、真 `scancel` 执行与真传输解锁）尚未接入且未现场核验；未来只有在完成最小可行修复、独立审查合法启用上下文与真实传输差分、并取证现场只读条件及主人全新授权后方可考虑。 |

---

## 二、重点审查项逐条核查

### 1. 打包时 `hpc/if8_batch.py`、`cascade/provenance.py` 替换，模型指纹语义及清单来源
- **打包隔离与来源（通过）**：`package.py#L63-L86` 仅在生成归档字节流时改写 `hpc/if8_batch.py` 与 `cascade/provenance.py`，工作树及 `cascade/train.py`（`0d2c9da...`）、`62fefce`、`02ab9b4`、`311dd1e`、`8d23297` 均未被改写；`if8-native-manifest.json` 严格绑定 47 个 Git blob。`before_window` 与 `site_inputs()`（`inventory.py#L106-L118`）拒收用户可写 JSON/env/flag（“仅元数据不能证明不可变性”）的设计原则正确。
- **指纹语义一致性（条件通过）**：`Inventory.fingerprint()`（`inventory.py#L98-L103`）校验 `cascade/qwen3.json["sha256"] == self.pins["model"]` 并返回与 `62fefce:cascade/provenance.py#L22-L42` 完全同构的 `{filename: sha256}` 字典，因此传递给 `provenance.require_pinned_source()`、`content_id()` 与 `train.py#L696-L697` 的 `model_id` / `model_sha256` 语义完全保持一致，消除了 18 分钟窗口内两次读取 3.4+ GB 权重的重复 I/O。
- **可用本地代码直接证实的问题 A（路径：`hpc/if8_window/package.py#L79-L84`、`hpc/if8_window/inventory.py#L121-L124`；触发条件：任何在已解包代码树中调用 `model_fingerprint(None)` 或由独立 `torchrun` 子进程调用 `cascade/train.py#L682` 的场景）**：
  - `package.py#L84` 将 `provenance.model_fingerprint` 全量替换为 `inventory.model_fingerprint`。
  - 原函数（`62fefce:cascade/provenance.py#L23`）对 `None` 安全返回 `None`（并支持其他适配器目录）；现替换后传 `None` 或非 `self.layout.model()` 均无法兼容。更关键的是 `Worker.training()` 启动的 `torchrun ... -m cascade.train` 是**独立子进程**，届时 `site_inputs()` 必须靠受保护的只读持久化站点/窗口上下文（绑定同一 `window.t0` 与 `package_sha`）才能同时向 `_inside` 和子进程 `torchrun` 提供结果。

### 2. 预检（`inventory`）与唯一正常零卡 Jupyter 入口、容器视角的兼容性
- **队列准入兼容（通过）**：`collector.py#L76-L95` 与 `policy.py#L118-L137`（`queue_proof`）允许已登记的单个 `0-GPU` `ood-jupyter`（`n2c48m24`、同用户同账号、`restart=0`、`RUNNING`、原提交时间匹配且 `jid < guard_jid`）与守护并存并写进 `"risk"`。
- **可用本地代码直接证实的问题 B（容器挂载与元数据硬冲突 — 必然失败；路径：`hpc/if8_window/inventory.py#L25-L67, L93-L103`、`hpc/if8_window/worker.py#L140-L155`、`hpc/container.sh#L6`；触发条件：一旦将来解锁 `site_inputs()` 并在 Singularity 容器内执行 `worker._inside`、`if8_batch.preflight` 或 `cascade/train.py`）**：
  - `before_window()` 在宿主机采集 `(self.image, self.overlay, data/*, model/*)` 的 `(resolve(strict=True), st_dev, st_ino, st_size, mtime_ns, ctime_ns)`。
  - 然而容器内部运行时，`inv.check(window)`（`L96`）再次执行 `self.layout.metadata()`，其中 `Layout.paths()`（`L32-L33`）尝试 `stat` `self.image` 与 `self.overlay`！可 `Layout.argv()`（`L60-L67`）**并未把系统盘 `.sif`（如 `/share/apps/images/...sif`）或 `scratch` 之外的 `.overlay` 绑定进容器路径**，且容器跨 `--bind` 挂点上的 `st_dev` / `resolve()` 也未必等于宿主机 `before_window` 视角——一旦运行必在容器内抛出 `FileNotFoundError` 或 `Refused("Mount or input changed")`！
- **可用本地代码直接证实的问题 C（预检环境与零卡 `ood-jupyter` 入口冲突；路径：`hpc/if8_window/inventory.py#L106-L108`；触发条件：从唯一正常 `0-GPU` `ood-jupyter` 会话内直接运行 `before_window`）**：
  - `inventory.py#L108` 检查 `not any(k.startswith("SLURM_") for k in os.environ)`。而实际唯一的零卡 `ood-jupyter`（如 `75804`、`75924`）本身即 Slurm CPU 作业，`SLURM_JOB_ID`/`SLURM_JOB_PARTITION` 必然存在，因此当前规则禁止在常规 `ood-jupyter` 中做预核验，迫使将来必须在非 Slurm 登录上下文完成预检或单独审查受限零卡 OOD 预检路径。

### 3. 进程身份、1 Hz 采集与草稿终态证据链
- **进程身份（设计扎实，`bridge.py#L20-L46, L63-L149`）**：外层 `Container.spawn` 用私有 session + `AF_UNIX SOCK_SEQPACKET` + `SO_PASSCRED` 读取内核不可伪造的 `(pid, uid, gid)`，按 `/proc/<pid>/stat` 出生 tick 防 PID 复用、解析 `/proc/<pid>/status` `NSpid` 首尾匹配宿主 PID 与容器 `data["pid"]`、核对 `os.getpgid == os.getsid == pgid != parent_pgrp`，全 6 阶段验证并绑定单一 `bound_peer` 与 `peer-0..5`，终由宿主侧写入 `peer_chain`，已全面替代原先 `journal.py#L61` 的单 PID 耦合。（注：真实 Singularity 下 `fd` 跨 `source /ext3/env.sh` 传递与进程组保持仅能现场核实。）
- **1 Hz 采集（`worker.py#L18-L32, L76-L115`）**：严格按单调 `1_000_000_000 ns` 网格采样，滞后跳过不补写，`DEVICE_TIMEOUT=3 s < GAP_NS=5 s`，`proc` 退出 `0` 后补采收尾，并保留宿主两级群杀（`_end_direct` 先停直接子进程 + 宿主 `Watch` `os.killpg` 清场全组且 `Container.poll()` 校验无残余成员）。
  - *可确认的小边界（路径：`hpc/if8_window/worker.py#L19, L102`、`native.py#L41-L42`；触发条件：当 `nvidia-smi` 单次阻塞刚好触及 `3.0 s`）*：外层 `bounded(_sample, timeout=3.0)` 与内层 `native.capture(..., timeout=3.0)` 等时，而内层超期后还需 `0.5 s` `proc.kill(); communicate(0.5)`，外层会在杀进程完成前提前 `0.5 s` 抛 `TimeoutError`（`fail-closed` 安全，只是略不干净；给外层 `DEVICE_TIMEOUT + 0.6` 或内层设 `2.4 s` 即可避免）。
- **草稿终态证据链（闭环严密，`payload.py#L63-L88`、`worker.py#L117-L127, L174-L179`）**：`seal()` -> `staged-draft.json` -> `telemetry.replay` -> `os.link(staged, draft)` 无覆盖硬链接 -> `samefile`/哈希复检 -> 删 `staged-draft` -> `BoundPublisher.publish("sealed")`（任一异常由 `Worker.finish` 删 `draft.json`）-> 宿主补写 `peer_chain` 与 `candidate`/`pending` -> `Guard.finish` 写 `terminal` -> `reconcile_native` 联审双终态、`pulse-1..seq`、`peer-0..5` 与 `draft.json`/8 检查点文件。失联后不可误签验收。

### 4. Slurm 读取、同步边界与守护关闭条件
- **Slurm 读取契约（`native.py#L25-L180`、`replay.py#L92`、`watch.py#L134-L138`）**：`capture()` 强制 `TZ=UTC`、`LC_ALL=C`、剥离本地格式环境变量、`shell=False`、严格白名单参数、拒 `stderr` 与超 `8 MiB`；`replay.job` 支持 `NumNodes` 为 `1`/`1-1`；`policy.py` 为跨节点时钟预留 `SKEW=2 s` 而不放宽总截止；`Watch.claim` 在 `SYNC=4 s` 同步出 `first_running` 后重验一次再写 `batch` 锁。
- **可用本地代码直接证实的读取紧临界 D（路径：`hpc/if8_window/native.py#L56-L78, L82, L168-L170`、`hpc/if8_window/guard.py#L16, L296`；触发条件：真实集群 `snapshot` 读或 `NODES` 返回接近 `0.8 s` 时）**：
  1. `NativeCollector.snapshot()` 内部 `_parallel` 上限为 `TIMEOUT = 0.8 s`，返回后同一次调用还要运行 `accounting.earlier` 与 `/scratch` 上的 `self.store.read("batch")`，而整个 `scheduler.snapshot()` 被 `Guard.tick()` 包在 **`IO_TIMEOUT = 1.0 s`** 内——并发读若耗时 `0.78 s`，剩余给 NFS 锁读不足 `0.22 s`（`fail-closed` 触发 `self.errors += 1`）。
  2. `NODES = ("scontrol", "show", "nodes", "-o")` 查询全集群所有分区节点，未限定 `b-19-[1-400]`，实网下比限定范围更接近 `0.8 s` / `8 MiB` 上限。
- **守护关闭条件**：`native._spawn` 与 `NativeCollector.cancel_if_same`（`L172-L180`，身份复核后调 `denied()`）继续合法闭锁。已明确实环境下非原子 `scontrol + scancel` 与 `SIGKILL`/`NODE_FAIL`/NFS 卡死仍不可能保证零延迟撤单，仅能保证不签收成果。

---

## 三、区分“本地可解决”与“只能新授权后现场核实”

| 类别 | 具体事项 |
|---|---|
| **本地可继续通过源码/设计收口的最小项** | 1. 分离 `inventory.py` 的“宿主机整包/.sif/.overlay 核验”与“容器内只读挂载目录核验”（不再在容器内 `stat` 未绑定 `.sif`/跨 namespace `st_dev`），并设计可供 `torchrun`（`cascade/train.py`）和 `_inside` 共同读取的受信任不可变清单机制（兼容 `model_fingerprint(None)`）。<br>2. 明确预检上下文究竟放在非 `SLURM_*` 登录环境还是经审核的 0-GPU `ood-jupyter` 例外。<br>3. 微调 `worker.py` `bounded(_sample)` 余量（`+0.6 s`）、协调 `IO_TIMEOUT` 与 `0.8 s snapshot` 嵌套时限、确认 `NODES` 是否限域。 |
| **只有未来获得新授权后才能在现场核实的事项** | 1. 真实 NYU Slurm 文本（`squeue`、`scontrol`、`sacct -D`、`sshare`/`TRESRunMins`）、全集群 `scontrol show nodes -o` 耗时、`0.8 s` 与 `1.0 s` 并发稳定性及 `scancel` 条件取消实际效果。<br>2. 真实 Linux Singularity 下 `pass_fds` 穿透 `source /ext3/env.sh`、`NSpid` 与 `getpgid == getsid == pgid`、多级 `torchrun`/`vLLM` 群杀实效、`/scratch` NFS 元数据与原子硬链接/缓存表现。<br>3. 真实 `.sif`、overlay、数据与权重基线及 `before_window` I/O 耗时，以及 CPU `CANCELLED by 0` 机制与当次双冷启/`sshare` 准入证据。<br>4. 首次 `IF8` 才能测出的 `43cb9a2` CUDA 过关、真步时（是否落入 `< 934 s`）、36,864 MiB 显存余量与 50 样本独立审核——**仅写入 `risks(e)` 披露，绝不设成首次 `IF8` 的前置条件**。 |

---

## 四、最小可行路径（无循环前提、无重复纯模拟、无实投许可）

1. **不再要求增加纯替身/纯模拟轮次**。`58272bf`/`45f868a` 的核心监控、1 Hz 采样、双端证据链与 Slurm 契约在离线边界内已足够成熟。
2. **仅当后续推进到真实启用（Trusted Site Context + Live Execution Transport）准备时**，在一个定向收口改动中同时完成三件事并送复审：(a) 解决第二节指出的 **`inventory.py` 容器内 `.sif`/挂载视图冲突**、`model_fingerprint` 子进程上下文与零卡 OOD 预检定位问题；(b) 补齐真实可审计的不可变现场挂载/清单信任源与真执行开关/`scancel --ctld` 路径，并微调嵌套超时；(c) 维持禁止将“未知回收定长”或“未测 IF8 步时”当成首次 `IF8` 前置死锁。
3. **现阶段继续严格禁止一切实投、试算、连接 HPC 或解锁开关**；未来即便首个 `IF8` 完成，前序评审的 `S1` 合并与 `+5`、`k=8` `MATH` 双波、过滤产率、`KL` 基准与独立四阶段 `B0` 门槛仍全部保留。
