# 静态差分复审：S1 正式来源封印与下游消费绑定

- **审核对象：** `e0-rl-stack@8c511154dd46286c3f0e39e5850b4dd12f06183f`（相对 `4a35b35`，含 `68fbc91`..`8c51115`）、`cascade-analysis@c0f551f`（相对 `944b655`，含 `321c096`..`c0f551f`）
- **基准对照：** `main@6cb8c87`（`PLAN.md` v2.3、`CHANGELOG.md`、`docs/plan/history/s1-76343-decision.md`）及前次审核 `review-plan-rl@6a5899b`（`docs/reviews/s1-e362-replacement-review.md`）
- **审核边界：** 仅做本地静态源码与契约差分；不运行 CPU 模拟测试、不审调度脚本、不接触 HPC/OOD 或在跑三路恢复对照、不碰原始日志/样本。

---

## 1. 阶段结论

1. **核心误收阻塞已基本封口（S1 来源封印层）：PASS（附 1 项下游字段绑定缺口与 2 项次要加固建议）。**
   对照 `6a5899b` 指出的无隔离标记、无 Slurm 终态核验、`execution.json == "complete"` 盲区问题，`8c51115` 与 `c0f551f` 已通过**三方独立外部凭据 + 全原件字节哈希 + 6 列 `sacct` 终态与进程日志核验**，封住 `76343` 误入、符号链接替身、自报 `s1_source_id` 放行，以及在正式入口漏传外部凭据的行为；`c0f551f` 同步兼容了前置重排（pre-batch requeue）下 `.batch`/`.extern` 空 `DBIndex` 场景。
2. **正式下游消费与分析侧：** **CONDITIONAL GO（需先补齐 1 项跨阶段 `s1_source_id` 校验缺口）。**
   - `e0-rl-stack@8c51115` 已将 `CASCADE_S1_SOURCE_ID` 写入正式 `evaluate`、`kl`（`reference.json`）及数学阶段 `run.json`；但 **`cascade-analysis@c0f551f` 尚未对这三类下游产物强制检查或核对 `s1_source_id`**，仅靠 `model_id`（$\pi_1$）对齐。
   - 另 `cascade/evaluate.py --formal` 未强制锁定全 5 个评测集，且代码本身无法单独证明某次干净重跑就是“时间顺序上第一份有效替代”——后者必须靠 Slurm 账本与外部先冻结 `CASCADE_S1_SOURCE_ID_FILE` 的现场程序证据闭环。

---

## 2. 端到端来源绑定追踪：能否漏标或用自报 ID 取代外部凭据

| 环节 | 关键实现位置 | 绑定与抗伪造机制 | 能否漏标或用自报 ID 绕过 |
| :--- | :--- | :--- | :--- |
| **76343 诊断归档与隔离** | `8c51115:hpc/failed_s1_integrity.py`、`docs/g0/76343-*`、`cascade/s1_source.py:73`、`analysis/s1.py:123`、`analysis/input.schema.json:108,123` | 76343 固化为 `FAILED_DIAGNOSTIC_ONLY`，记录 `76343` 与 `76343.batch` `FAILED 1:0`、`76343-terminal.psv` SHA-256；双仓硬编码拒绝 `job_id == "76343"`。 | **不能。** 即使篡改 `execution.json` 为 `complete` 并自建外部 ID，`job_id == "76343"` 与非 `COMPLETED 0:0` 均直接拒绝。 |
| **Merge 发布** | `8c51115:cascade/merge.py:31-37,82-85`、`cascade/s1_source.py:20-120` | 仅接受原件非软链 `checkpoint-96` 与固定 Qwen3-1.7B 底座；merge 前后两次执行 `seal()` 核对 `run.json`（S1/k=1/seed=100/if/b=8/microbatch=2/beta=0/lr=1e-5/warmup=10/len=2048）、`execution.json`（`complete`, `steps=96`, `resume=None`, `adapter_root` 精确路径）、`events.jsonl`（严格 2 行 `incomplete->complete`）、`logs/<job>.out`（首行单条 `Job <job> <run> node=... restarts=N`、单条 V0 pool 正常关闭、禁错误词）、6 列 `s1-terminal.sacct`（父与 `.batch` `COMPLETED 0:0` 且时间覆盖 `[started_ns, ended_ns]`）、`checkpoint-96` 全 8 文件与 `r=64`；重载误差 `<= 0.001` 后写入 `diagnostic_only=false`、`s1_source`、`s1_source_id`。无诊断合并分支。 | **不可用未正常退出的诊断件合并。** 注意：`merge` 是 `s1_source_id` 的生产方而非外部凭据消费方，因此对本身已完整且无错的 S1 干净运行可生成 `merge.json`，但未获外部冻结 ID 前下游不会放行。 |
| **`require_stage1`** | `8c51115:cascade/provenance.py:91-119`、`cascade/s1_source.py:122-142` | 读取 `merge.json` 验证底座 `source_id`、`actual == expected == report["model_id"]`、漂移上限、`step/adapter_id`，并调用 `verify_source()`：必须同时具备 `CASCADE_S1_SOURCE_ID`、`CASCADE_S1_SOURCE_ID_FILE`（普通单硬链文件、非软链、严格位于 `model` 与 `CASCADE_S1_RUN` 之外）、`CASCADE_S1_RUN`；复算 `seal(CASCADE_S1_RUN, model_id)` 及 `adapter_sha256` 与外部文件完全一致。 | **不能。** 漏传任一环境变量、省略 `diagnostic_only=false`、将固定 ID 文件放入候选/运行目录，或仅在 `merge.json` 自报 `s1_source_id`，均被 `verify_source()` 拒绝。 |
| **`evaluate` 正式模式** | `8c51115:cascade/evaluate.py:85-90,104-109,151-155` | `--formal` 要求完整面板（禁 `--limit` / 自定义 template）与非空 `--model`/`--step`/`--stage1-id`，调用 `require_stage1`；写出 `formal=True` 与 `s1_source_id`；若传 `--baseline-summary`，校验其 `s1_source_id == CASCADE_S1_SOURCE_ID`、`model_id == stage1_id`、`step == 0`、`formal=True`、`adapter_id is None`。 | **不能伪造正式 S1 来源；** 未加 `--formal` 仅输出诊断摘要（正式分析拒绝）。**但见 §3 缺口 2**：`--formal` 未限制 `--benchmarks` 必须包含全 5 个评测集。 |
| **`KL` 正式模式** | `8c51115:cascade/kl.py:41-48,104-106,127-142`、`kl_contract.py` | `sample --formal` 调用 `require_stage1`、锁死 `256×4` 与双域 holdout 哈希、写入 `s1_source_id` 并运行 `check_bank`；`score --formal` 重验 `check_bank`、调用 `require_stage1`，且强制 `metadata["s1_source_id"] == CASCADE_S1_SOURCE_ID`。 | **不能。** 跨次 S1 抽样题库或非正式题库均在 `score --formal` 被拦下；`--if-savings` 仅限非 `{0,48,96,144}` 步且受 `stage1_id` 绑定。 |
| **Stage 2 协议与训练** | `8c51115:cascade/protocol.py:70-88,106-136`、`cascade/train.py:695-755` | `freeze_balanced(..., synthetic=False)` 调用 `require_stage1(stage1_model, stage1_id, step=0)`；`validate_stage2`（`P1/I1/I2/R`）在初始化 CUDA 前调用 `require_stage1` 校验 `args.model` 与外部凭据；`train.py` 对数学 `G0` 调用 `require_stage1`（L701），`pool is not None` 时将 `s1_source_id` 写入 `run.json`（L746-747），`STAGE2` `--resume` 再次调用 `require_stage1`（L753）。 | **运行时不能绕过外部凭据。** 仅协议 JSON 本身未冗余记录 `s1_source_id`（见 §3 缺口 3）。 |
| **分析正式入口** | `c0f551f:analysis/__main__.py`、`e0.py`、`records.py`、`formal.py`、`figure.py`、`s1.py` | `--e0`、`--experiment-input`、`figure --report`、`convert`、`read`、`analyze`、`display_data` 在 `kind == "EXPERIMENT"` 时全量调用 `check_merge(..., s1_files=...)` $\rightarrow$ `s1.verify_source` $\rightarrow$ `independent_id`；强制 4 个 `--s1-*` 参数齐全且 `--s1-source-id-file` 在运行/候选/导出根目录之外（非软链、单硬链），逐字节复算 `checkpoint-96`、`run.json`、`execution.json`、`s1-terminal.sacct`、`s1-log` 并校验 `s1_source_id`；支持 pre-batch requeue 的空 `DBIndex`；`--archive` 无法绕过 `LEGACY` 对 `EXPERIMENT` 的禁令与 `check_merge`。 | **在 S1 merge 入口不可漏标或自报 ID 替代；** 但 **下游 `eval`/`kl`/`runs` 的 `s1_source_id` 跨件校验在分析侧缺失**（见 §3 缺口 1）。 |

---

## 3. 遗留具体问题与可定位缺口

### 缺口 1（中，需修补）：`cascade-analysis@c0f551f` 未检验下游 `eval`/`kl`/`run` 的 `s1_source_id`
- **位置：** `c0f551f:analysis/formal.py:14-23`（`check_reference`）、`44-90`（`check_evidence`）、`93-113`（`evidence`）；`c0f551f:analysis/e0.py:441-509`（`run_config`）、`578-622,670-695`（`convert`）；`c0f551f:analysis/records.py:508-511`。
- **现状：** `e0-rl-stack@8c51115` 已专门把 `s1_source_id` 写入 `evaluate/summary.json`、`kl/reference.json` 及数学阶段 `run.json`；但 `c0f551f` 在导出与分析读取时只从 `merge.json` 拷贝了 `s1_source_id`，下游仅检查 `model_id == s1_id`（$\pi_1$ 权重哈希），既不要求也不核对这些下游文件中的 `s1_source_id == merge["s1_source_id"]`。若下游文件漏标 `s1_source_id`，或存在同权重哈希的预封印产物混用，`cascade-analysis` 无法在离线核查中拦截。
- **最小修补：** 在 `formal.evidence()` / `check_reference()` / `check_evidence()` 及 `e0.run_config()` / `convert()` 中，针对 `EXPERIMENT`（`cascade-v2.2-1` 后含正式标记出口及 `e352` 导出）透传并核对 `s1_source_id == merge["s1_source_id"]`。

### 缺口 2（轻，建议补全）：`cascade/evaluate.py --formal` 未锁定 5 基准全集
- **位置：** `8c51115:cascade/evaluate.py:86,93,193`（对照 `analysis/e0.py:61,313-315`）。
- **现状：** 传入 `--formal --benchmarks ifeval` 即可生成带 `"formal": True` 与有效 `s1_source_id` 的 `summary.json`，而 `analysis/e0.py` 只核查 `ifeval`（541）与 `math500`（500）并忽略其余三个基准（`ifbench`、`gsm8k`、`mmlu_redux`）。这不影响 S1 来源绑定，但与 `PLAN v2.3` 全 5 基准评测要求不完全对齐。
- **最小修补：** `evaluate.py` 在 `formal=True` 时要求 `tuple(dict.fromkeys(args.benchmarks)) == BENCHMARKS`（或 `set(args.benchmarks) == set(BENCHMARKS)`）。

### 缺口 3（加固项，不构成当前外部凭据绕过）：跨端细则差异与边界行为
1. **协议文件未内置 `s1_source_id`：** `8c51115:cascade/protocol.py:75-78` 仅把 `stage1_id`（$\pi_1$）写入 `protocol.json`。运行时 `validate_stage2` 仍会强制校验 `CASCADE_S1_SOURCE_ID_FILE`，故正常外部钉死后不会绕过；如后续跨次运维复用脚本，将 `s1_source_id` 一并写入并哈希进 `protocol.json` 更稳妥。
2. **S1/G0 边界标记：** `8c51115:cascade/train.py:610` 的 `--stage` 默认可为 `None`，且无 `--diagnostic-only` 命令行标记；`train.py:752` 对 `G0` `--resume` 不复查断点 `checkpoint.json`（但 `train.py:701` 仍查 `args.model` 的 `require_stage1`）。由于 `seal()` 强制 `stage == "S1"` 与 `resume is None`，均不能作为 S1 混入正式链。
3. **离线 `analysis/s1.py` 与在线 `cascade/s1_source.py` 的校验粒度差：** `c0f551f:analysis/s1.py` 跨平台校验离线文件（`s1-terminal.sacct`、独立 `--s1-log`、`run.json`、`execution.json`、`checkpoint.json`、`trainer_state.json` 及 `s1_source_id == independent_id`），但未复检 `execution.json` 的 `[started_ns, ended_ns]` 是否落在 Slurm 父作业/ `.batch` 时间窗内、未复检 `events.jsonl`、`r=64` 与 4 个 `.pt` 优化器/rollout 状态、训练超参全集以及 `"Closed 2 vLLM V0 pools with zero outstanding blocks"`（后者偏运行时特征，只要 `CASCADE_S1_SOURCE_ID_FILE` 来自经 `seal()` 产出的正式归档即已覆盖）。

---

## 4. 预先固定替代规则、诊断隔离与正式评分前必须留存的证据

依据 `main@6cb8c87`（`PLAN.md` §5.2、`history/s1-76343-decision.md`）与 `8c51115:docs/g0/production.md`：

1. **代码保证 vs 无法由代码单独保证的现场条件：**
   - **代码可强制：** 绝不接受 `76343`、崩溃/非正常退出/非 0:0 Slurm 终止、断点恢复（`resume != None`）、缺失 `vLLM` 池干净关闭、错配超参或无外部文件佐证的自报 ID。
   - **代码无法单独证明（须现场账本与审核人工锁定）：**
     1. 候选取自修复后底座上**时间顺序第一份**满足全部条件的新跑（非多跑择优）；必须在发跑前清账，并在任何正式 `+5` 评测看分前锁定 `CASCADE_S1_SOURCE_ID_FILE`。
     2. 独立前提（另案三路 step-8 严格恢复对照结项、无双孪生漂移，及孤立干净退出验证）已成立。
     3. 实机 NYU Burst 上 `logs/<job>.out` 首行格式（`Job <job> <run_name> node=... restarts=N `，且无提前于首行的 Slurm 输出破坏 `lines[0]` 匹配）与 `<work>/logs/<job>.out` 相对路径、实际 `TZ=UTC sacct -D -nP` 行格式完全符合 `cascade/s1_source.py` 预期（调度脚本与实机格式未纳入本次静态代码范围）。
2. **替代 S1 进入正式 `+5` / KL 评分前必须留存的最小证据清单：**
   - **前序门控结项：** 孤立进程干净退出证据、三路 step-8 严格恢复对照结论（若出现孪生漂移必须停判），以及确认该次运行为 `76343` 之后首份有效 `S1` 的 Slurm 账本记录（保留全部重排/失败作业记录）。
   - **原始 S1 运行现场与校验文件（`CASCADE_S1_RUN`，非软链）：** `run.json`、`execution.json`、`events.jsonl`（2 行完整性生命周期）、未修改的 `s1-terminal.sacct`（`TZ=UTC sacct -D -nP -j "$job" -u "$USER" -o JobID,DBIndex,State,ExitCode,Start,End`）、原始 `logs/<job>.out`、完整未软链 `checkpoint-96/`（全部 8 个文件），以及本次替代运行自身的每 8 步存档、步时/显存、激活组/样本、`metrics.jsonl`、`reward_samples.jsonl`、文件完整性清单与**基于新样本重做的 50 题盲审**（`76343` 的 `49/50` 绝不沿用）。
   - **合并与独立冻结凭据：** `cascade.merge` 产出的独立 BF16 目录与 `merge.json`（含 `diagnostic_only=false`、`s1_source`、`s1_source_id`、参考前向 log-prob 漂移 `<= 0.001` 指标与 $\pi_1$ `model_id`）；以及在执行任何正式评测/KL 评分前，把 `s1_source_id` 写入独立外存单硬链常规文件（位于 `CASCADE_S1_RUN`、合并模型目录与分析候选目录之外），作为 `CASCADE_S1_SOURCE_ID_FILE` 与 `--s1-source-id-file` 的唯一外部锚点。若有效替代仍不足 `+5` IFEval（且 `production.md` 提示 `< 400/541`），须立即停跑诊断，不得同配置重跑 `seed=100` 刷分。
