# IF8 受限实际接口源码复审

2026-12-12，依据 `review-plan-rl@d3e6113` 第三、四节及 `if8-guard-revision.md`。工程分支 `e0-rl-stack` 上的源码提交为 `dad3bf9` 和 `58272bf`。本轮只使用本地历史记录、人工数据和无害的本地子进程。没有访问 OOD、集群、真实工件、设备或模型，没有任何试算、排队、撤单、批准凭据或新增 GPU 费用。**实投仍禁止，G0 未通过。**

## 复审对象

[固定清单](if8-native-manifest.json) 指向 `58272bf66b197e4294d75fa975e564405dc3e58f`。本地 `artifacts/raw/g0-local/if8-native-58272bf.tar` 含 47 个清单成员及内置 MANIFEST，共 512000 字节。整包 SHA-256 为 `7ca795e28231c4a9b1f4fc1b38acf38cd58c64151b126e1af4c5552da3aaa337`，内置清单 SHA-256 为 `7eb6a8f426900722ba7153108d438d905341423c31af64d525f0f25c1293bed7`。历史包 `02ab9b4`、`311dd1e`、`8d23297` 及各自报告引用均用本地 Git 对象重建，逐字节匹配原 tar 和 JSON 清单。没有改写旧文件。

- [打包脚本](../../hpc/if8_window/package.py) 保留 `62fefce` 的 `cascade/train.py`，其 blob 与 `43cb9a2` 同为 `0d2c9da33781044fcef8f977504a50d1f9c16ea6`。G0 单次 IF8 仍为 Qwen3-1.7B 非思考，seed 100，k=1，b=8，每组 8 条，r64，微批 2，最长 2048，学习率 1e-5，预热 10 步，8 步止并保存 checkpoint-8。无续跑或改参。
- 需单独审核两处**仅在归档时**的 I/O 调整。冻结的预检和训练原来各会调用一次全量权重哈希。包内 `hpc/if8_batch.py` 继续移除旧驱动、降级为暂存草稿，并改从已核验的数据清单定位模型。包内 `cascade/provenance.py` 仅将 `model_fingerprint` 的实现转到 [inventory.py](../../hpc/if8_window/inventory.py)。预检、训练读取相同的逐文件 SHA-256 字典，模型 ID 算法以及训练定义不变。未使用开发版训练脚本，工作树中的这两个原文件均未改。
- `before_window` 仅用于守护前的完整核验，拒绝 Slurm 作业环境。要求独立的 SIF 和 overlay 基线、固定模型版本、全部分割文件和代码清单，保存逐文件路径、设备、inode、大小、mtime、ctime。完成时刻加 2 秒仍须早于 t0。窗口内只核对这批输入的身份和清单，禁止回退到全量散列。新产出的检查点、监控日志等仍按原规则散列。**元数据不能证明不可变性**，所以 `site_inputs()` 目前固定拒绝，不能传入可编辑的 JSON 放行。未来必须另审合法的窗口前核验上下文、受信清单来源与只读挂载，含宿主与容器视角的路径可见性。普通 Slurm Jupyter 不满足本版的预核验条件。

## 已实现的受限路径

| 边界 | 代码与本地验证 | 仍须取证 |
|---|---|---|
| [读取传输](../../hpc/if8_window/native.py) | 固定 argv，UTC 和 C locale，禁 shell，检查退出、stderr、大小及耗时。复用原队列、已登记零卡入口、课程余额、DBIndex 父子记录与回执解析。采集冷启动节点的公开调度字段。两份旧账并读，当前守护、GPU 和 sacct 三读并发，共用 0.8 秒上限，外层快照 1 秒。拒绝迟到、越界 ID 和重复回执。 | 真实字段、权限、延迟、并发读取负荷、账本入库时序与现场配额未知。无投递或试算客户端。撤销路径只核对当前身份后拒绝，真实条件撤销与失联清理须独立核准。|
| [批次准入](../../hpc/if8_window/watch.py) | 只接受 NumNodes 为 1 或 1-1。控制器事件领先本机最多 2 秒，两个控制器时间仍须有序。排他登记后在同次 batch 等待最多 4 秒，以首次合格 RUNNING 的时刻和序号记账。写 batch 前后均重验租约、预算及原工作截止，复查跨过同步边界不重置期限。 | 实际时差、文件可见延迟和 CPU 提前回收机制尚无结论。|
| [容器与进程组](../../hpc/if8_window/bridge.py) | 私有 session，单独传递 Unix SOCK_SEQPACKET 描述符。每阶段由内核 SCM_CREDENTIALS 给出外层 PID 及 UID/GID，核对 NSpid 首尾、PGID、SID、进程出生 tick 和日志摘要，回 ACK 前保存身份。不同容器 PID 可合法通过。首次绑定后换人、重复 PID、改写整组身份、丢 ACK 或遗留进程组均拒绝。接收链摘要随候选结果绑定，正式对账需调用 `worker.reconcile_native`。 | Windows 本机用替代的内核响应验证分支。原 MSYS POSIX 私有组测试覆盖多级进程 TERM/KILL。尚未证明 Linux 容器保留描述符和 PGID、内核映射、进程清场及 Slurm 的信号传播。|
| [训练驱动](../../hpc/if8_window/worker.py) | 私有进程组内探测与 torchrun 参数固定。用单调时钟按 1 Hz 网格采集，独立查询进程状态和租约，干净退出后再采一次。延迟时跳过错过的时隙，禁止补写。每条观察只取一次 trace 增量，退出后另做一次 final 完整性检查。设备读取须小于 3 秒，观察间隔最多 5 秒。测试中一个独立 Python 子进程按自己的节奏写 8 个合成更新，读数超过 8 条。| 真实 CUDA、V0、首个优化步、性能、采样开销和显存均未测。离散读数可能漏掉瞬时峰值，设备 MiB 与框架保留字节分开。|
| [草稿发布](../../hpc/if8_window/payload.py) | 在独占新目录核对暂存草稿身份、8 步、512 条、原始设备日志与哈希。先验租，同目录硬链接原子创建 draft，禁止覆盖，复验身份和哈希后移除暂存名。失联、存储错误和终态证据不全不签收。| 真实共享盘硬链接、缓存、刷盘和延迟未测。宿主 SIGKILL、NFS 卡死或控制器失联无法保证即时清理。残留草稿不表示验收。|

主模块和各适配模块以 DENIED 退出。实际进程调用 `_spawn`、容器内外入口和受信输入读取均有固定拒绝，原守护也拒绝使用非模拟调度端。没有命令行参数、环境变量或模拟凭据能开启上述传输。测试只在测试作用域替换底层调用，实际执行本机无害子进程。没有创建第二个调度或监视方案。
## 门槛及账本

沿用[原守护要求](if8-window-v3.md)。CPU 自真实启动 t0 起最长 1920 秒，覆盖至少 1890 秒。延迟 180 秒且绑定时至少余 120 秒，同号重排限首次 batch 之前。准入、工作、绝对截止分别为 t0+420、+1500、+1590 秒。保留 16 秒停机余量、2 秒守护节拍、8 秒租期、5 秒最大复核间隔和 TERM 5 秒后 KILL 等待 1 秒。1080 秒 GPU walltime 可能包含上电，按 130 秒上电及停机余量估算，预估工作必须严格短于 934 秒，同时满足实际剩余时间。实测 IF8 未知，不能据此宣称能按时完成。

`5f2807a` 保守历史为 7269 + 118 + 136 = 7523 秒，包括已知配置 6376 秒。原 G0 总额 18000 秒，剩余 10477 秒。按未来单次含配置清理 1800 秒计算，预留后为 8677 秒，本轮实际新增 **0 秒**。这些均为历史预算，现场仍须核对 sshare、TRESRunMins、全部重复和未结记录、课程规则、全局配置上限（72000 秒与可用余额 15% 取较小值）、唯一提交者和独立保护。只考虑原课程单卡 A100。10 分钟内至少两个未排除节点有真实冷启运行记录，且至少一个在最近 5 分钟内。缺证、风险不明或预计越界均维持拒绝。

## 本地复现

从工程工作树执行下述纯本地核验。构建函数只读取本地 Git 对象，不需要网络或权重。

```python
import json
from hpc.if8_window.package import ROOT, assemble, sha

pin = json.loads((ROOT / "docs/g0/if8-native-manifest.json").read_bytes())
data, report = assemble(pin["guard"])
assert report == pin and sha(data) == pin["tar_sha256"]
assert (data, report) == assemble(pin["guard"])
```

```text
python -B -m pytest -q tests/test_if8_window.py tests/test_if8_batch.py tests/test_if8_guard.py tests/test_g0_segment.py tests/test_g0_candidates.py tests/test_summary.py tests/test_if8_evidence.py tests/test_if8_interfaces.py tests/test_if8_native.py --tb=short
```

Windows Python 3.11.9 冻结后全套 **337 项通过，0 跳过，117.34 秒**，含原 279 项和 58 项[适配测试](../../tests/test_if8_native.py)。九个入口（主模块、collector、runtime、artifacts、payload、native、inventory、bridge、worker）均以非零状态返回 DENIED。

研究端原脚本 `check_if8_telemetry.py`（SHA-256 前八位 `df8f19d3`）在上述整包哈希上返回 0。合成 31000 MiB 和边界 36864 MiB 通过，36865 MiB、空流和单读数被拒绝。合成数据字段齐全，可盲选 50 组。没有真实 IF8 数据、独立奖励审核或新增训练结果。

请原 Google 端复核本次源码和清单。未来还需补齐上表现场约束、独立保护和条件撤销的可行性，另行取得主人全新书面单次授权及当次核查证据。当前版本不能进行现场核查或申请。即使未来 IF8 完成，S1 关口、k=8 两波和 MATH 过滤等仍须另验。
