# `if8-native-fix` 差分定向复审（`14dedf9` / `74c18ef` / `acc6fc6` 对照 `45f868a` 与 `13e09c8`）

**审核对象**：`e0-rl-stack@acc6fc6`（`docs/g0/if8-native-fix.md`、`docs/g0/if8-native-fix-manifest.json`）、冻结源码 `74c18ef`（含 `14dedf9`、`384f3f15...` 47 文件包），严格对照 `45f868a`（`58272bf`）与前次评审 [if8-native-review.md](file:///research notes (not in repo))（`13e09c8`）。  
**范围声明**：纯离线静态差分审计，未连 HPC/OOD、未试算或投递、未改动工程、未运行测试或训练。**真实放行与实投许可不在本次范围，仍维持禁止。**

---

## 一、本地收口结论

- **离线源码与测试候选（`74c18ef` / `acc6fc6`）：ACCEPTABLE / 本地修正阶段正式收口（停止继续纯本地修复与模拟迭代）**。
  - 原 `13e09c8` 指出的 **3 项本地冲突及 3 项嵌套/范围紧临界、Windows 租约交叠冲突、以及第 356 项延迟写盘拦截位置偏差均已在代码和测试层真正解决**；9 个执行/控制入口仍全部不可绕过地 `DENIED`；前 4 版归档均可按 Git 逐字节重现。
  - 本次差分未引入新的源码确定性错误，仅带回此前预检就有的“容器内二次核验 `~2 × 3.4 GB` 权重散列时间代价”，属已有风险透明度范畴而非代码 bug。后续无需更多本地纯模拟回合，仅当将来进入“真实站点信任上下文 + 真执行开启”时另行对接并复审增量。

---

## 二、逐项差分核实

### 1. 原 `13e09c8` 三项本地冲突及紧临界是否真正解决 —— **全部已解决**
1. **`hpc/if8_batch.py` 与 `cascade/provenance.py` 替换恢复（解决冲突 1）**：
   - `hpc/if8_window/package.py` 新增 `OLD_IO = (NATIVE, "dad3bf9...")` 仅用于兼容重现旧版 `45f868a`；对新版 `74c18ef`，完整恢复原 `62fefce:cascade/provenance.py`，且包内 `hpc/if8_batch.py` 恢复执行 `file_sha256(DATA) == DATA_SHA`、`bash hpc/qwen.sh` 与 `require_pinned_source(model, model_fingerprint(model))`（仍保持去除 `main()` 及 `if8.json -> staged-draft.json` 降级，原训练文件 `cascade/train.py` `0d2c9da...` 不变）。
   - `tests/test_if8_native.py` 的 `test_fingerprint_in_fresh_process` 验证了独立子进程中 `model_fingerprint(None) is None` 及真实按字节计算 `.safetensors` 摘要，不依赖父进程注入清单。
2. **宿主与容器视图分离（解决冲突 2）**：
   - `hpc/if8_window/inventory.py` 将 `check` 拆为 `check_host`（供 `worker._outside` 调用，核验完整 `Layout.metadata()`）与 `check_container`（供 `worker._inside` 调用，仅校验 `_window`、`Path.cwd() == scratch` 以及 `code`、`scratch/{hpc,cascade,data,.cache/huggingface/hub}` 与 `model` 6 个容器内路径存在、非 symlink 且 `os.statvfs(p).f_flag & os.ST_RDONLY` 置位），不再访问宿主机外置 `.sif`/`.overlay` 或跨命名空间比对 `st_dev`/`st_ino`。
   - `tests/test_if8_native.py` 的 `test_pre_window_only` 显式验证删除 `.image`/`.overlay` 文件且禁用 `Layout.metadata()` 时 `check_container` 仍通过，而 `f_flag=0` 时拒绝。
3. **预检与唯一正常零卡 `ood-jupyter` 兼容（解决冲突 3）**：
   - `inventory.before_window` 移除一刀切禁用 `SLURM_*`，改用 `_current_portal()` 双查（`artifacts.inspect` 前后）验证：独立登记 `(owner, jid, submitted)`、30 秒新鲜个人全队列仅有该 `ood-jupyter`、`scontrol` 实读 `replay.job(..., require_alloc=True)` 确认 `ReqTRES` 与 `AllocTRES` 均零卡且 `n2c48m24`/`restart=0`/`RUNNING` 未过期，并核对当前进程 `SLURM_JOB_*` 环境变量。入口 `_portal_records()` 与 `site_inputs()` 保持固定 `DENIED`。
   - **唯一需要注意的确定性操作顺序**：因 `_current_portal()` 校验 `personal_queue == (jid,)`，工程流程将来必须按“先在唯一 `ood-jupyter` 内运行 `before_window` 完成大文件哈希 -> 再由同一入口提交 `IF8w-guard`”顺序执行，不可颠倒。
4. **嵌套超时与 `NODES` 范围收紧（均已修正）**：
   - `hpc/if8_window/worker.py` (`_sample`) 将内层 `native.capture` 超时收紧为 `runtime.DEVICE_TIMEOUT - 0.6 = 2.4 s`，为 `0.5 s` 杀进程与 `0.1 s` 交接留出完整余量（`test_reserved_device_cleanup_and_limited_nodes` 覆盖）。
   - `hpc/if8_window/native.py` 将 `NODES` 限缩至 `("scontrol", "show", "nodes", "b-19-[1-400]", "-o")`，并将 `NativeCollector.snapshot` 改为 4 路并发 `_parallel(control(cpu), lookup(gpu), accounting, read_claim)`，消除原先 `0.8 s` 后再阻塞 NFS 读的风险（`test_parallel_controller_and_claim_reads_requeue` 覆盖）。

### 2. Windows 读租约交叠与第 356 项延迟写盘注入修正 —— **已真正解决**
- **Windows 共享删除与 POSIX 语义覆盖**：`hpc/if8_window/guard.py` 新增仅针对 Windows 下 `"lease"` 文件的 `_lease_reader`（`CreateFile` 共享 `1|2|4` 即含 `FILE_SHARE_DELETE`）与 `_replace_lease`（`SetFileInformationByHandle` `FileRenameInfoEx` + `REPLACE_IF_EXISTS | POSIX_SEMANTICS`）。Linux 下仍走原 `path.open("rb")` 与 `source.replace(destination)`；原有 `samestat(lstat, fstat)` 防替写校验、`active()` 双查 `revoked` 及两次读取上限不变。`tests/test_if8_window.py` 新增两项测试覆盖持有未关闭旧拍句柄时原子推进下一拍与撤租，以及在 `_lease_reader` 中途强制推进后拒用旧拍。
- **第 356 项延迟写盘注入**：`14dedf9` 初次失败确系 `tests/test_if8_evidence.py` 原测试拦截 `Path.replace` 导致在 Windows 上未命中 `_replace_lease`；`74c18ef` 仅将该测试拦截点统一改至跨平台共用的 `guard._replace_lease`（其余 46 个包成员未动），放行真实 OS 改名后校验撤租清理 `lease` 与 `lease.part`、`errors == ["Revoked"]` 且线程退出。文档报告最终 `384f3f15...` 包全套 356 项通过、0 跳过，`check_if8_telemetry.py` 返回 0，9 个入口均 `DENIED`。

### 3. 指纹与额外读取开销评估 —— **语义一致，代价已如实量化**
- 语义上已完全回归 `62fefce` 原版：预检与训练读取同一套权重字典与 `DATA_SHA`，`if8_batch.SPEC`、`model_id`/`model_sha256` 完全一致。
- 代价如 `docs/g0/if8-native-fix.md` 诚实分析：相对 `58272bf`，窗口内增加约 `2 × (权重 + 元数据) + IF 文件` 的散列读取（单算 `~3.4 GB` 权重按 `100/250/500 MiB/s` 约为 `65/26/13 s`）。这一读取量本身正确可信，但会直接压缩 `1080 s`（扣 `130 s` 上电与 `16 s` 停机后仅约 `934 s`）内原本紧张的余量——因此未来实测估时**必须将该实际哈希耗时计入 `projected_seconds < 934`**，若遇冷盘速度偏慢（如 `~65 s`）叠加 `902 s` 级训练预估则会逼近或超过 `934 s` 门槛，届时应按规则拒绝而非硬跑。

---

## 三、区分“源码确定性情况”与“需现场确认的行为”

- **源码确定性情况**：本轮差分中未发现新的本地确定性 bug；所有本地可控逻辑（入口 `DENIED`、原 3 项冲突、Windows 租约共享/替换、延迟写盘注入、4 路 `snapshot` 并发与 `2.4 s` 设备抓拍余量）均在本地边界下成立；已知未实现仅为主观故意闭锁的 `_portal_records()`、`site_inputs()`、真 `native._spawn` 与真 `scancel`。
- **只能新授权后在现场确认的行为**：
  1. 真实受信任的站点登记源、不可变 `Inventory` 持久化挂载上下文、`os.ST_RDONLY` 上游只读真实性及宿主/容器路径可比性（开启前仍需再对真实现场挂载与真撤单传输作一次定审）。
  2. 真实 `/scratch` 缓存下 `2 × 3.4 GB` 散列实耗时与对 `< 934 s` 的实占比例、真实 NYU `scontrol show nodes b-19-[1-400] -o` / `sacct -D` / `sshare` 返回与 4 并发 `0.8 s` 延迟。
  3. 真实 Linux 容器下 `pass_fds` 穿透、`NSpid`/`pgid==sid`/两级群杀、`if8_batch.preflight` 调用 `bash hpc/qwen.sh` 在容器 `cwd=scratch` 下的实际表现、NFS 原子硬链接/缓存表现，以及 CPU `CANCELLED by 0` 机制和首次 `IF8` 实卡步时与显存。

---

## 四、下一次主人授权后需检查的最小顺序

1. **解锁前定审（仅实装真传输与可信挂载时）**：审查受信任的只读站点清单来源、`_portal_records()` 与 `site_inputs()` 的真实接入、真实 `scancel --ctld` 路径及真执行开关实现。
2. **零卡现场核查与窗口前预检（0 GPU）**：从唯一允许的零卡 `ood-jupyter` 检查无多余排队/未结作业、核对课程限制、实时 `sshare`/`TRESRunMins` 与真 `.sif`/overlay/数据/模型基线，**先**跑完 `before_window` 全量哈希再固化清单（在提交新守护之前完成）。
3. **实时准入门禁与风险签字**：核验同分区 10 分钟内至少 2 个非排除 `b-19-*` 节点冷启 `RUNNING`（至少 1 个在 5 分钟内）、唯一 `--test-only` 落窗，并确认含窗口内二次散列预估与 `CONFIGURING` 后的 `projected_seconds < 934 s`，由主人书面确认承担 `risks(e)` 后发放单次许可。
4. **单次受保护 `IF8` 执行与终态审查**：守护运行至双终态后执行 `worker.reconcile_native` 对账与研究端 512 选 50 盲审（不把需要该步才能取得的步时/显存/CUDA 实测反设为本步前提；完成后仍保留全部既有 `S1` 与 `P1` 前 `k=8 MATH`、`>=3,000` 过滤、KL 基准与四阶段 `B0` 门槛）。
