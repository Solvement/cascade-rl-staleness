# IF8 第三版接口离线复审

2026-12-12，`e0-rl-stack`，对照 `4db3768` 第三节。**仅供复审，实投仍禁止。** 本轮无 HPC、OOD、试算、投递、真实调度命令、GPU、模型或训练。未产生任何授权或自动化。历史核算沿用[前一版](if8-window-v2.md)，本轮新增 GPU 费用为零。既有预算数字不能替代未来的实时核查。

| 范围 | 已写入和离线核验 | 仍需现场或另行审核 |
| --- | --- | --- |
| Slurm | 只读参数结构、UTC 标记、超时、归一化、一次性回执、身份核对和撤销意图 | 没有外部执行传输层。控制器返回格式、异常延迟、真撤销效果均未知 |
| 生命周期 | 排他锁、完整队列证据、同一入批限时同步、外层监督、跨进程日志、双终态复核 | 分布式时钟、NFS、控制器失联和节点突然消失 |
| 运行驱动 | 固定容器、探测、训练及设备读取接口，按同一进程组边界注入本地合成负载 | 真实 Singularity、torchrun、驱动、vLLM、首次 CUDA 步、耗时与显存 |
| 工件 | 可信清单与外部只读指纹接口，人工文件的正负测试 | 真实 SIF、overlay 独立基线及快照与分割文件的现场比对 |

## 两个接口问题

先在 `79f8d18` 上用 Rig 复现。仅守护 ID 时通过，加入另一个 ID 时拒绝。GPU 已 RUNNING 而上一份租约仍为 CONFIGURING 时立即拒绝，未写 batch，待下一次守护更新才可进入。[75821 的历史队列](if8-status.txt) 同时出现 75804 与 75819，[74989 的记录](74989-state.txt) 同时出现 74977 与 74986。两份展示行都不能单独证明完整身份。

**建议允许预登记零卡入口和守护短暂并存。** 先结束入口会中断核账能力，还会引入释放时间与短窗口的竞态。采用以下限制，不自动关闭 Jupyter。

- [采集器](../../hpc/if8_window/collector.py) 取得本人未按分区或账号过滤的完整队列，保留原文和每个 ID 的细节。守护必须是启动时的同一份记录。最多允许一个额外的入口，须与预登记的 ID 和 UTC 提交时刻完全一致，且属本人、课程账号、`n2c48m24`、`ood-jupyter`、单节点、零 GPU、正在运行、无重启。队列仅有守护也可接受。未登记、未知、字段缺失、重排、第二个入口、其他作业或读取失败均拒绝。
- 此采集器的完整快照须经一次性消费，不能用旧的单 ID 替身降级替换。原队列、登记依据和归一化身份纳入风险记录与心跳链。仅保留旧单元测试的独立内存替身。
- [监督端](../../hpc/if8_window/watch.py) 在原 `if8-window-v1.once` 内增加一次性 `admission` 记录。初次观察仅允许同一绑定、守护、重启号、预算和截止均有效的 CONFIGURING 或 RUNNING。若是前者，在同一入口每 250 ms 重读，最长 4 秒，所有原有期限仍优先生效。只读租约，不续期。已有 RUNNING 可直接进入。只有重新验证 RUNNING 才原子创建唯一 batch，复查后才允许子进程开始。等待期间撤租、过期、读错、失联或超时均中止。重复进入不能撤销先前持锁者。验收重查从 admission 经 batch、pending 至 terminal 的绑定与守护脉冲。覆盖先后相差 0、2、3.75 秒与超时等情形。

## 账目与不确定响应

[回放解析器](../../hpc/if8_window/replay.py) 处理单行控制器文字、时间偏移、空字段及通用和 A100 专用 GPU TRES。若两种 GPU 写法同时出现必须一致，只计一次。没有 GPU 项的 CPU 必须有明确 CPU 请求。其他 GPU 类型或多义值拒绝。读请求模型要求 `TZ=UTC`，每个采集调用限 0.8 秒，外层仍有独立超时。只接受预录文本。`Receipt` 只消费一次现有的单 ID 回执，可附匹配的集群名。响应丢失、多行、状态不明、外集群或已消费时只能核账。`cancel_if_same` 重新核验用户、账号、分区、名称、ID、首次提交绑定和资源后，仅在内存记意图，不能执行真实撤销。

[对账程序](../../hpc/if8_window/accounting.py) 支持[历史 11 列](window-gpu.psv)及追加 User、Account、Partition、JobName、Submit 的 16 列输入。前者只能用于历史查证。按 DBIndex 连接父行与 .batch/.extern，核对 ID、节点、时间、重排号和所有非空身份字段。允许 step 结束比父行晚至多 2 秒，费用只取分配父行。重复相同行去重，冲突、孤立 step 或间隔缺口拒绝。父行与 .batch 均 COMPLETED 且各自退出码 0:0 才能认作成功。进入过 batch 的失败不能重试。无 batch 行只能证明没有该条记录。未分配零秒与已分配折叠零秒分别记录，后者无法定价时停止。

- [历史账户表](window-account.txt) 的九组父行与 step 包括末尾相差 1–2 秒的故障，只有 74986 满足成功条件。仍活跃的历史采集入口 75924 在这张快照里没有终态，本轮未取新数。
- 79 行单卡记录还原为 73 条父记录、61 次分配、7,269 秒。74419 已分配折叠零秒且有取消的 .batch，不账外补零。74989 已进批失败，637 秒。75821 九次分配 928 秒，随后取消等待零秒。原 118 秒差额和 136 秒监视余量保留，总计 7,523 秒，G0 余 10,477 秒，未来整次仍须预留 1,800 秒。
## 外层、负载与外部文件

- [驱动接口](../../hpc/if8_window/runtime.py) 固定记录容器、Python 探测、冻结批处理的 `torchrun` 参数和单设备 `memory.used` 查询。命令仅作为数据供比对。`FixtureIO` 没有执行命令的能力，只有隔离的合成子进程会真实启动。它向测试目录写入合成轨迹，设备数据来自独立读数流，`Trace.update` 将读数绑定到已完成步数。`JournalChild` 在外层读取带同一 PID 与绑定键的日志，`Watch` 独立监督至终态。现场如容器与发布者 PID 不同，当前实现会拒绝，需要验证进程组和 PID 命名空间后另审。
- 每次读数前后分别检查租约与撤销标记。单设备读取硬超时 3 秒，独立观测间隔上限 5 秒。5.3 秒阻塞被 3 秒超时截停，另一个用例模拟跨样本空洞 5.1 秒，触发间隔拒绝。测试含训练启动挂起、检查点写盘临界、撤租、失联、存储故障及异常退出。冻结版封存先写 `staged-draft.json`，再核验租约才改名为 `draft.json`。临时草稿不是成功记录。故障注入后没有有效待验收或终态记录。离散采样仍可能错过瞬时尖峰。
- 本机没有已运行的 Linux Python 环境。利用已安装的 Git for Windows MSYS Perl 5.38.2，在其 POSIX 兼容层实测 [私有会话首领及其子进程](../../tests/if8_group.pl)。两者都忽略 TERM。Python `Group.stop` 通过测试管道把信号操作转发给本地 POSIX 实现，测试端只允许操作自己建立的组，不从调用方接收 PID。等待 5 秒后 KILL 整组，回收首领并核实工作进程消失，清理在 7 秒上限内。总停机余量仍为 16 秒。这没有验证 Linux 内核、Singularity、Slurm cgroup 或不可中断驱动 I/O。没有启动 Docker、安装组件或访问集群。
- [外部工件检查](../../hpc/if8_window/artifacts.py) 是只读函数，需提供独立可信的镜像、overlay 哈希和固定代码树。读取前后比对文件身份、大小、修改时刻和 SHA-256，核对 `hpc/data.sha256`、固定 Qwen3-1.7B revision 和逐文件哈希，限制快照链接到本仓库快照或其 blobs。测试仅用人工微型文件，未创建真实基准，也未绑定任何外部执行器。真实核验应在短窗口前完成，必须防范核验后替换与非只读挂载。

CPU 覆盖仍须从实际启动 `t0` 算起。32 分钟上限，至少覆盖至 +1,890 秒，入批总门禁 +420 秒，工作结束 +1,500 秒，绝对截止 +1,590 秒。1,080 秒卡时可能包含配置。原完整评审门槛、单卡课程限制和首次诊断风险声明保留。新版本没有实测训练时间、真实奖励、CUDA 通过或 G0 通过的证据。

## 冻结与复现

`25b4728` 加入接口、同步与故障替身，`8d23297ddb6651f2f77fa191ab3550d8712474c2` 固定队列快照和入批证据链。文档提交不参与封包。`62fefce` 训练定义和 `43cb9a2` 的 seed 修复不变。`02ab9b4`、`311dd1e` 两份归档分别与旧清单及重新构建内容逐字节一致，未改写。

[第三版清单](if8-window-v3-manifest.json) 覆盖 42 个文件，另有内置清单。工作区本地 `artifacts/raw/g0-local/if8-window-8d23297.tar` 为 450,560 字节。两次构建一致。

- 整包 SHA-256 为 `dfb92ddc80d284402c5e4fbe1d45e2d49fdc1cd402f70b6e3f5d70056f8214c6`。
- 内置清单 SHA-256 为 `ee42c0d4ea3ae1f466b2f3a8d2f4655d4c2114b40ce2a2af1b8b122bd1578577`。

```python
import json
from hpc.if8_window.package import assemble, ROOT, sha
pin = json.loads((ROOT / "docs/g0/if8-window-v3-manifest.json").read_bytes())
data, result = assemble(pin["guard"])
assert result == pin and sha(data) == pin["tar_sha256"]
assert assemble(pin["guard"])[0] == data
```
Windows Python 3.11.9，最终整套 **279 项通过，0 跳过**，含原 200 项、75 项[接口测试](../../tests/test_if8_interfaces.py)和 4 项新增[跨进程故障](../../tests/test_if8_window.py)。运行命令如下。

```text
python -B -m pytest -q tests/test_if8_window.py tests/test_if8_batch.py tests/test_if8_guard.py tests/test_g0_segment.py tests/test_g0_candidates.py tests/test_summary.py tests/test_if8_evidence.py tests/test_if8_interfaces.py --tb=short
```

研究端独立脚本 `check_if8_telemetry.py`（SHA-256 前八位 `df8f19d3`）在最终包返回 0。正常 31,000 MiB 与等号 36,864 MiB 通过，36,865 MiB、空流、仅一条读数均拒绝。正常合成数据满足盲选 50 组的字段要求。五个入口 `hpc.if8_window`、`collector`、`runtime`、`artifacts`、`payload` 均实测 DENIED、退出 1。

请原 Google 端复审。已准备的代码只能做离线接口测试。真实传输、容器进程和外部工件仍需独立冻结复审，未来现场证据与主人全新单次授权缺一不可。本材料不能作为投递许可。