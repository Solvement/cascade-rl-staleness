# IF8 定向修复与复核

2026-12-12，`e0-rl-stack` 本地源码 `14dedf91724dfe32cfb92a96dc9ea4a355122138`，针对 `45f868a` 独立复跑及 `13e09c8` 复审。**仍禁止实投。** 只使用了历史文本、临时文件和无害的本机子进程。没有访问 HPC、OOD、真实工件或模型，没有创建会话、调用真实调度器、试算、申请、撤单、训练或签发授权。本轮新增 GPU 用时 0 秒。

## Windows 租约冲突

在本机 Windows 10.0.26300、CPython 3.11.9、`45f868a` 的临时目录中，按下列顺序保持默认读句柄打开。原始异常为 `lease.part -> lease` 的 WinError 5，随后撤租路径删除 `lease` 报 WinError 32，异常链保留两者。第 32 拍后写第 33 拍失败，`lease.part` 和 `pulse-33` 字节相同，已有 `revoked`，后续 `h.inspect()` 报 `Refused: Revoked`。

```python
import sys, tempfile
from pathlib import Path
sys.path.insert(0, "tests")
from test_if8_window import Rig

with tempfile.TemporaryDirectory() as tmp:
    r = Rig(Path(tmp))
    r.bind()
    h = r.running()
    h.claim(r.advance)
    with (r.store.root / "lease").open("rb") as reader:
        r.advance(0.25)
```

独立复跑原始残留是第 34 拍，撤租发生时尚无 staged-draft、pending 或 terminal。上述实验复现了一种会造成相同残留的读写冲突。原失败没有保留对应的 Windows 异常链，**不能断定同一根因**。

单独使用 `FILE_SHARE_DELETE` 的临时文件对照仍在 `Path.replace` 得到 WinError 5。[守护代码](../../hpc/if8_window/guard.py) 因此只对 Windows 租约使用共享删除读句柄和 `FileRenameInfoEx` 的原子覆盖与 POSIX 语义。其他记录及 Linux 继续使用普通只读打开和原子替换。没有先删后写、重试、放宽检查或忽略 I/O 失败的路径。不支持该语义的文件系统或仍有不共享删除的外部读者时会拒绝，不能保证任意手动 `Path.open` 都兼容。

用真实守护读端 `guard._lease_reader` 重做上述交叠，旧句柄读到 32，新读者读到 33。保持 33 打开时撤租成功，路径消失，随后拒绝读租。新增 [两项回归](../../tests/test_if8_window.py) 分别检查持有句柄时换拍及撤租、在 `Store.record` 内强制交叠后依据原有文件身份检查拒用旧拍。保留原两次读取上限、校验和与撤销标记。写盘故障场景仍须观察到实际注入、暂存草稿存在且 draft、pending、terminal 均不存在。心跳线程意外 I/O 错误会进入失败信息。

## 预检与归档差分

- [预检](../../hpc/if8_window/inventory.py) 在完整核验前后检查同一登记身份与启动时间。需要独立登记、30 秒内的本人全队列和控制器记录。唯一正在运行的入口须为本人、课程账户、登记 ID 和提交时间、`n2c48m24`、`ood-jupyter`、单节点、无重启、请求与实际分配均零卡，且匹配本进程作业环境。无环境、凭环境自报、未登记、多作业、缺分配、过期或失联均拒绝。`_portal_records()` 保持固定拒绝，仅测试替换其返回值。没有新增现场采集或部署入口。
- 宿主在窗口前完整核验，在窗口内复查宿主身份。容器只核对同一窗口、包、工作目录和可见只读挂载，绝不访问宿主镜像、overlay 路径或跨命名空间比对设备号。只读标志不能替代可信挂载来源和实际字节核验。`site_inputs()` 仍拒绝。
- [归档](../../hpc/if8_window/package.py) 恢复 `62fefce` 原版 `cascade/provenance.py`。训练定义与 `43cb9a2` 同一 blob，预检与第三版一致，仍移除旧驱动并仅暂存草稿。预检核对训练 split 和模型，独立训练进程再次从字节计算指纹，保留 `model_fingerprint(None) is None`。独立 Python 子进程只读取人工文件，等长改写后摘要随之改变，不依赖父进程清单或上下文。
- 仅在既有适配接口调整嵌套预算。设备命令给 2.4 秒，留 0.5 秒回收与 0.1 秒交接，外层仍为 3 秒。批次锁与三项调度读并发，共用 0.8 秒，整拍仍为 1 秒。节点查询范围取自[存档分区记录](74945-test-only.txt)的 `b-19-[1-400]`，没有复用历史排除清单或发出查询。

## 时间代价

相对 `58272bf`，窗口内额外逻辑读取量约为 `2 × (权重 + 模型元数据) + IF 训练文件`。训练原本就要遍历数据和加载权重，这些未重复计入增量。按[已有 BF16 理论估算](capacity.md)每次权重约 3.4 GB，两次约 6.8 GB。只算权重，假设有效读取加散列速率为 100、250、500 MiB/s，分别需约 65、26、13 秒。另有元数据、数据文件和共享存储抖动，实际大小、缓存命中与耗时均未测。

窗口前大文件完整核验仍须先完成。未来估时须将上述开销算入预检与训练，连同其他工作严格小于 934 秒，并符合当时实际余量。原 1080 秒 GPU 时限含上电，130 秒上电假设和 16 秒停机余量不动。CPU 上限 1920 秒，准入、工作、绝对截止仍为 t0+420、+1500、+1590 秒。原 G0 上限 18000 秒，历史保守已用 7523 秒、其中配置 6376 秒，余 10477 秒，单次预留 1800 秒后余 8677 秒。未取得新账，不更改账本。

## 回归与文件复核

首轮 `14dedf9` 为 **355/356**，包括原 `test_real_elapsed_private_child[writing]` 通过。失败的是 `test_late_writer_removes_lease_after_revoke` 的 `ready.wait(2)`。它拦截了 Windows 已不再调用的 `Path.replace`，故没有触发指定竞态。首包不验收。`74c18ef` 把拦截点移至双平台共用的 `guard._replace_lease`，在撤租后调用真实的本机文件替换。原等待上限、异常与文件断言保留，增加源和目标路径、线程退出、撤销标记和暂存文件清理检查。清单比较证实 47 个文件只有 [tests/test_if8_evidence.py](../../tests/test_if8_evidence.py) 变化。没有改动守护或重试未变的失败用例。

[最终清单](if8-native-fix-manifest.json) 指向 `74c18efb1eaf67d1f4e459b4294c6174d0b274bf`，本地包 `artifacts/raw/g0-local/if8-native-fix-74c18ef.tar` 共 522240 字节。整包 SHA-256 为 `384f3f1519f86b73394e222c550db20b1618b3811fe838234ec1ac6a147a7094`，内置清单 SHA-256 为 `01edc4b99a4c24d1cfdb39d9863e9d648ac6e0ec51fee8efbde9ad36d9dfc44a`。旧版 `02ab9b4`、`311dd1e`、`8d23297` 和 `58272bf` 都逐字节重建并匹配旧清单，没有覆盖旧包。

```python
import json
from hpc.if8_window.package import ROOT, assemble, sha
pin = json.loads((ROOT / "docs/g0/if8-native-fix-manifest.json").read_bytes())
data, report = assemble(pin["guard"])
assert report == pin and sha(data) == pin["tar_sha256"]
assert assemble(pin["guard"]) == (data, report)
```

```text
python -B -m pytest -q tests/test_if8_window.py tests/test_if8_batch.py tests/test_if8_guard.py tests/test_g0_segment.py tests/test_g0_candidates.py tests/test_summary.py tests/test_if8_evidence.py tests/test_if8_interfaces.py tests/test_if8_native.py --tb=short --durations=23
```

最终包全套一次运行 **356 项通过，0 跳过，120.71 秒**，其中 `[writing]` 用时 2.38 秒，原始故障注入断言和延迟发布用例均通过。九个入口均以非零状态返回 DENIED。研究端原脚本 `check_if8_telemetry.py` 对最终包返回 0，合成 31000 与 36864 MiB 通过，36865、空流和稀疏采样拒绝，盲选字段齐全，合成数据可取 50 组。

## 现场界限

仍需独立复审和主人新授权。实际登记来源与新鲜队列、只读基线与挂载、CPU 与 GPU 两个宿主的文件身份可比性、Slurm 字段和延迟、条件撤销、Linux 命名空间和信号、共享盘行为、CPU 提前回收、课程限制及实时费用和冷启动依据未核实。没有测得真实 IF8 预检、首步、吞吐、峰值或奖励盲审。继续保留全部 G0 与下游门槛。真实调度、启用和信任源均未接通。
