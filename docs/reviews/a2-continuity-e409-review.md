# 独立复审：A2 连续运行 / 失败前缀与 `e409` 快照防重拉（`c3b0bc1` & `d542def`）

- **工程侧标的：** `e0-rl-stack@c3b0bc1e9480f05975f6a6ada20fcad6f27cfbb0`（含 `832dd3f`、`82f169c`，相对 `6b0d017`）
- **分析侧标的：** `cascade-analysis@d542def4ab49c6821e1d4a6099ebba66ad88c5ab`（相对 `506fd20` 及既有 `2ee5922`/`35fa992`）
- **规范基线：** `main@223f5d0`（`docs/plan/PLAN.md` v2.3、`docs/plan/history/continuous-run-decision.md`）
- **复审范围：** 仅核验 A2 已提交硬条件、代码与 Git 对象审计及隔离 `analysis.test_e409` 运行；未改动工程/分析/主线分支，未连接 HPC 或外部服务，未重审 `A1` 与 `A3` 现场项，不授权 `P1` 或任何实训发射。

---

## 1. 总结论

- **A2 已提交代码与分析契约：PASS（已关闭；未发现可触发阻断缺口）。**
  `e0-rl-stack@c3b0bc1` 与 `cascade-analysis@d542def` 闭合了连续运行、外部账本/快照链、`82f169c` 第 32 步坍塌后 `TIMEOUT` 重拉漏洞、`P1` 四次原始面板证据与主协议冻结绑定、以及跨 `S1` / attempt / 域的评测与双域 KL 防混用条件。
- **隔离定向测试执行结果：**
  1. 在不含 `.git` 的 `d542def` 纯归档目录执行 `python -m unittest -q analysis.test_e409`：`Ran 5 tests in 0.000s`，`OK (skipped=5)`（跳过原因：`'both pinned local writers and CPU torch required'`，因归档副本缺少 `.git` 对象库，且 `py -3.11` 亦缺 `scipy`）。
  2. 在该隔离归档副本中仅通过只读环境变量 `GIT_DIR` 指向 `review-plan-rl/.git`（含 `82f169c` 与 `c3b0bc1`）并以本地 Python `3.14.3`（`torch 2.12.0+cu130`）运行 `python -m unittest -v analysis.test_e409`：**全部 5 项测试主体断言均实际执行并通过（`ok`，耗时 `13.312s`）**；仅 `tearDownClass` 清理 `\\?\...` 长路径临时目录 `82f169c/SYNTHETIC/evidence/registers/.../external` 时报 Windows `OSError: [WinError 145]`（`-q` 同为 `Ran 5 tests in 14.169s FAILED (errors=1)`，属 Windows 临时目录清理问题，非业务断言失败）。

---

## 2. 六项硬条件逐项核对

| # | 核查项 | 工程侧 (`c3b0bc1`) | 分析侧 (`d542def`) | 结论 |
|---|---|---|---|---|
| 1 | 正式与 `math G0` 禁用 `resume` / 拼接 / `.batch` 后重启，允许 `.batch` 前 `REQUEUED` | `cascade/continuity.py:continuous()` 覆盖 `P1/I1/I2/R` 与 `(G0, math)`。`hpc/submit.sh` 强制 `BATCH=8`、`RESUME=0`、`--protocol/--protocol-id/--stage1-id`、预登记 `CASCADE_ATTEMPT`、`--requeue` 与 `continuity bind`。`cascade/train.py` 在 `parse_args`、`validate_stage2`/`math_pool.check_run`、`continuity.cell/enter`、`train_policy` 与 `CascadeTrainer._load_from_checkpoint` 多层拒绝 `--resume`/`RESUME!=0`。`hpc/gpu.sbatch` 在进容器前执行 `continuity batch`，重进即写 `duplicate-batch-*` 并因 `set -euo pipefail` 终止；`enter` 重进写 `duplicate-process-*`。`G0 k=8` 由 `verify_steps`、`hpc/math_audit.py` 与 `tests/test_continuity.py:test_g0_two_waves_and_restarts` 验证两波 `lag 0..7` 完整性；`hpc/g0.sh`/`diagnostics.sh` 缺上述参数且用 `math_train.jsonl`，无法进入训练。 | `analysis/continuity.py:single_process`、`analysis/ledger.py:allocations` 与 `process_evidence` 仅允许 `.batch` 之前的 `REQUEUED`（且 `SLURM_RESTART_COUNT == len(parents)-1` 与 `job.out` 单行 `Job <id> ... restarts=N` 一致），拒绝任何 `duplicate-*`、非单一 `.batch`、`len(events.jsonl) != 2` 或 `resume != None`。`G0` 属进 Stage-2 前门禁，按设计在 `analysis/continuity.py:phase/verify` 中从 Stage-2 实验汇总过滤。 | **已修复** |
| 2 | 首有效 attempt、全量账本与外部快照链跨阶段防篡改与防回滚 | `cascade/continuity.py` 在 `evidence/stage2/<cell_id>/<ordinal>` 用 `xb + fsync`（`publish`）落盘；`history()` 在首个 `outcome != "technical_failure"` 处截断并禁止后续 ordinal；`Journal` 与 `verify_steps` 校验 `start.json`、`step-001..NNN.json` 哈希链、64 条样本原始字节与检查点清单。`cascade/register.py`（`extend`/`chain`/`capture`/`resolve`）将每份完整 `external/`、`register.json`、`snapshot.json` 存至 `evidence/registers/<register_id>/`，校验 `sequence` 严格递增、`previous_snapshot_id`、`extension` 只增不改及独立锚定 `CASCADE_SNAPSHOT_HEAD`。 | `analysis/snapshots.py`（`lineage`/`read_snapshots`）强制 `stage2-ledger` 与 `stage2-head-file` 位于 manifest/run 之外，核对全部历史快照只增不删不改、`head` 防回滚以及最新快照与当前 `evidence/stage2` 逐字节一致。`records.read_with_pool` 与 `figure.display_data` 对所有 `EXPERIMENT` 输入执行 `continuity.replay`；`--archive` 强标为 `HISTORICAL` 且 `continuity.historical` 禁止混入 `e401` 字段或晋升 `EXPERIMENT`。 | **已修复** |
| 3 | 第 32 步奖励坍塌 + 后续 `TIMEOUT` 等技术失败分类不覆盖算法结果 | 针对 `82f169c` 漏洞，`cascade/continuity.py:close_attempt` 先完整转存 `failure-execution.json`、`failure-events.jsonl`、`failure-metrics.jsonl`、`failure-reward_samples.jsonl` 及 `failure-manifest.json`。`failure_record` 调用 `failure_prefix` 逐字节复算保留的失败前缀、链哈希、`math_pool` 题序、group/exposure ID 与 64 样本二值求和，再调用 `pilot_evidence.first_collapse`；只要命中 M6（连续 20 个 8 步窗口严格 `< peak/2`）或 `nonfinite`，即便 `disposition` 因 `sacct TIMEOUT` 返回技术失败，也强覆写为 `outcome = "algorithm_outcome"`（记录 `first_collapse`）并阻断 `000002`；前缀缺失或损坏则置 `"unresolved"` 同样阻断；未坍塌技术对照（`control`）与具完整原始日志/异常/`repair.diff`/`validation.log` 哈希的工程故障可归为 `technical_failure` 并保留第 1 次后顺延 `000002`。 | `analysis/ledger.py`（`failed_event`、`attempt_files`、`review_failure`、`scan_entries`）与 `analysis/metrics.py:collapse_step` 独立重演整条失败链与坍塌判据，拒绝篡改 `terminal.json` 将 `algorithm_outcome` 伪标为 `technical_failure`，亦拒绝工程审计证据/签名不符或缺失前缀的重跑。 | **已修复** |
| 4 | `P1` 4 次原始面板证据、选定 attempt 与同源 `S1` 绑定进主 `protocol.json` | `cascade/protocol.py:freeze_pilot` 与 `freeze_balanced` 分离 `P1` 预冻结与主冻结；`cascade/pilot_evidence.py`（`collect`/`verify`）按序重跑 `CELLS=((1,101),(1,102),(8,101),(8,102))` 的全量基准与 4 个 step-48 面板（逐条重算打分、核验 `checkpoint-48`、`metrics.jsonl`、`s1_source_id` 与五选定字段 `{attempt_id, cell_id, terminal_id, register_id, snapshot_id}`），生成 `p1_evidence` 并锚定 `CASCADE_P1_EVIDENCE_ID`；发射期 `validate_stage2` 调用 `pilot_evidence.bound` 核对。 | `analysis/continuity.py:verify` 与 `analysis/snapshots.py:pilot_evidence` 验证 `pilot` 与 `main` 同 `stage1_id`、`s1_source_id == merge["s1_source_id"]`、`shared_lr`、所有 `P1` 终态早于主冻结 `frozen_at_ns`、`archive.precedes_main`（禁止 `P1` 快照提前出现 `I1/I2/R`），重算 4 份原始 `traces.jsonl`/`summary.json`/`checkpoint-48` 与 `(wins - baseline)/5` 增益。 | **已修复** |
| 5 | 形式评测（分片/全量）与双域 KL 不可跨 `S1`、跨 attempt 或跨域混用 | 评测侧：`cascade/evaluate.py` 与 `eval_contract.py` 对 `--formal` 绑定 `require_stage1` 与 `continuity.evaluation_identity`（5 个选定字段 + `s1_source_id` 写入每条 trace 与 `summary.json`）；`--reuse-panel` 要求 `panel_complete`，按 `stage/step/model_id/adapter_id/s1_source_id/traces_sha256` 重判全部样本，并逐条核对 reused traces 匹配当前 `continuity`。KL 侧：`kl.py` 与 `kl_contract.py` 在 `reference.json` 固定 `s1_source_id`、`model_id`、`HOLDOUTS` 及分域 `domain_banks[math/if]`；`score_checkpoint` 验证 `check_bank`、`run.json` `s1_source_id`、`evaluation_identity`，`--if-savings` 仅限 `I1` 且保留 `{0,48,96,144}` 与 matched 步双域。 | `analysis/e0.py`、`panels.py`、`formal.py`、`banks.py` 与 `continuity.py:verify` 重建基准原始输入、`SELECTION` 绑定与 `archive.bind`（`S1` 禁止携带 `SELECTION`，全部 Stage-2 `eval_evidence`/`kl_evidence` 必经 `archive.bind` 校验，因此 `e0.py:338` 对 `not binding` 的 `S1`/历史分支不会放行缺失选定标识的当前 Stage-2 实验点）；`banks.py` 要求 `math` 与 `if` 的 `rows_sha256`/`token_sha256` 互异、逐 token/种子重建 `domain_proofs` 并跨导出锁定唯一 `shared["reference"]`；`--if-savings` 仅限 `I1 sparse` 非 `48` 倍数步单域 `math`。 | **已修复** |

---

## 3. `analysis.test_e409` 静态覆盖与运行边界

`analysis/test_e409.py` 全量 5 项测试覆盖核验（与上述 `GIT_DIR` 只读实跑及 `c3b0bc1` `tests/test_failed_prefix.py`、`tests/test_pilot_evidence.py` 对照一致）：
1. `test_evidence_and_first_valid_attempt`：核验 `SYNTHETIC` P1 四单元选择顺序 `[2, 1, 1, 1]`（首 attempt `91001` `BOOT_FAIL` 保留）、快照链 `[3, 5]`、`SYNTHETIC PASS` 原始面板计分 `[200, 220, 240, 260, 280]`、`gain_pp = [4, 8, 12, 16]` 及 `pilot_evidence.bound`/`pilot_evidence` 拒绝篡改 `stage1_id`、`s1_source_id` 或逆序替换。
2. `test_no_formal_authority_or_rollback`：拒绝 `SYNTHETIC` 充当正式凭据、拒绝旧快照回滚（`snapshot head mismatch` / `rollback`）、拒绝快照内文件修改或头篡改。
3. `test_rehashed_foreign_observation`：将第 `0` 个 P1 面板某行 trace 替换为第 `1` 个 `attempt_id` 并同步重算 `traces_sha256` 与 `summary_sha256` 后，仍被 `pilot_evidence` 拦截。
4. `test_engineering_review_requires_original_evidence`：隔离验证 `cuda_oom` 工程故障审核对原始 `terminal.sacct`、`job.out`、`failure-execution.json`、`repair.diff`、`validation.log` 哈希的一致性校验，篡改 `repair.diff` 后在生产与分析双侧降级为 `unresolved` / 抛错。
5. `test_timeout_before_and_after_fix`：完整复现 `82f169c` (`old`) 在 8 步 32/64 奖励 + 24 步 `0`（第 32 步坍塌）+ `TIMEOUT` 后误放行 `000002` 的反例，以及 `c3b0bc1` (`fixed`) 在同样场景输出 `algorithm_outcome`（`first_collapse = 32`）并阻断 `000002`、缺失 `metrics.jsonl` 输出 `unresolved` 阻断、无坍塌对照 (`control`) 允许 `000002` 且篡改 `failure-reward_samples.jsonl` 仍被拦截。

---

## 4. 「已修复」vs「现场待验」明确区分

- **已修复 / 代码与分析门禁已闭合（`c3b0bc1` & `d542def`）：**
  以上第 2 节 1–5 项所涉全部协议/代码逻辑、`82f169c` 坍塌后超时重拉漏洞、外部快照只增防回滚、`P1` 到主协议原片重算绑定、`S1`/attempt/域防交叉混用、以及 `G0` 两波连续与负向重启单测。
  *非阻塞微观测记录：* `cascade/continuity.py:446` `failure_record` 对失败 `terminal.sacct` 时间戳采用 `%Y-%m-%dT%H:%M:%S`（未像 `s1_source.py` 与 `analysis/s1.py` 那样宽容可选微秒 `.ffffff`），属 fail-closed 行为；另外在 `checkpoint-8N` 写盘期间、`step-(8N).json` 密封前被强杀会因 `metrics.jsonl` 多出一行未密封步而归为 `unresolved` 阻断重拉（符合“证据不完整即阻断”契约）。
- **现场待验（CPU 审查与合成单测不能替代）：**
  1. 实机 Slurm 环境 `sacct -D -nP` 六列真实输出格式（含是否存在小数秒、`.batch` 之前真实 `REQUEUED` 与 `SLURM_RESTART_COUNT` / `Job ... restarts=` 对账、集群文件系统的 `xb + fsync` 原子性）。
  2. 原既有未决前置：`A1` 固定微批隔离反向确定性排查；`A3` `76595` 完整 `S1` 终态、`merge.json`、`+5` 门槛、6 列 `sacct`、KL 银行与外部 `CASCADE_S1_SOURCE_ID_FILE` 封存；`pi_1` 冻结后的实机 `G0 k=8` 两波显存/步时/50 题盲审及 `76564` 第 16 步评估主人决断（`e402`）。
