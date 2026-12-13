# 独立审查：`main@bce894f`、`e443`、`e456` 与工程 `32f5ce6`（及 `32cc7b4`、`77106` 本地存档）

- **审查基线与只读边界：** 接续 `review-plan-rl@463aad7`，核对 `main@bce894f`（`docs/plan/PLAN.md`、`CHANGELOG.md`、`history/ifeval-letters-twin-decision.md`）、工程端 `e0-rl-stack@32f5ce61382f0f48f20b64cb45e48108a125821f`（及紧随落地的 `32cc7b404566690639399f7a87a559ce3b3ef643`）、工程本地只读存档 `e0-rl-stack/artifacts/raw/g0-local/77106` / `76450-ops` / `76368-ops` / `76564-checks`，并单列检查 `cascade-analysis@d542def` 之上未提交的分析端联动工作区。不披露任何提示词或生成文本、个人路径、账号或各模型准确率得分；不访问 HPC，不改其他工作树，不联网发布。

---

## 1. 总结论

1. **计划与工程主链路基本对齐：** `main@bce894f` 已完整吸收 `e432`/`e440`/`e443` 规则及 `463aad7` 审查建议；`e0-rl-stack@32f5ce6` 实装了不改 `4f8b1d34` 源码、逐题隔离 `1122`/`1129`、绑定 `ifeval_protocol_id` 与独立子进程重放证明的正式协议，且已在 Linux 现场生成并本地验证 `77106/e440-linux.json`（`b26d7487...`）及 `base`/`greedy` 两套非覆盖重评存档。
2. **`76564` 第 16 步孪生诊断隔离（注意提交粒度）：** `32f5ce6` 本身仅含 `e440` 主协议与重放模块；`76564` `Full-1`/`Full-2` 第 16 步诊断隔离实际落在紧邻的 `32cc7b4`（`cascade/twin_eval.py`、`evaluate.py --twin`），代码层面双路与正式路径严格隔离，但现场尚未运行两路评测产出且训练侧 `G0+if` 仍缺 `--resume` 硬阻断。
3. **是否阻挡实际 `S1` 验收：**
   - **不阻挡工程侧执行 `S1`（`pi_1`）在线评测与重放存证：** Linux 配置签名、已重评 `base`（`76450`）以及 `evaluate.py` / `pilot_evidence.py` 验签链已就绪。
   - **阻挡完成「完整 `S1` 正式验收签字」：** ① `pi_1` 本身的 `e440` 正式面板尚未在 `77106` 落地；② 消费侧 **`cascade-analysis` 仍为未提交状态，且 `676` 联合字母枚举与字面标点（`#`/`!`）仅接通到 `B0` 与 `base`，尚未在 `s1`/`e0`/`report` 中接通 `S1 vs base 76450`（`>= 28/541` 门禁及全 `676` 翻转计数）**。

---

## 2. 逐项核对：原始输入、逐题随机状态、来源与全量逐位重放、孪生隔离

| 核对维度 | 已验证事实（`32f5ce6` / `32cc7b4` 与 `77106` 本地只读核验） | 缺口与说明 |
|---|---|---|
| **原始输入与不可变锚点** | `ifeval_protocol.py:protocol()` 锁定 `google_revision=4f8b1d34...`、`ifeval.jsonl`（`e3da06a7...`，`541` 题无重复）、官方 4 个 `.py`（与 `formal_panel.json` 一致）及 `sys.modules[...].__file__`、固定 `langdetect_seed=0`。本地交叉核对原件：`76450-ops/{summary.json,traces.jsonl}` 字节哈希精确等于 `ifeval_rescore.py` 钉死的 `BASE_SUMMARY=e507d738...`、`BASE_TRACE=a8185aac...`，且 `77106/base/traces.jsonl` 与原件逐条匹配 `541/541`（`original_row_sha256`、`response`、`answer` 全同）；`76368-ops/b0-live/{protocol.json,runtime.json}` 精确等于 `5fadb7ba...`、`b8822109...`，`68/68` 原始 `greedy` 批次 SHA-256 及 `2,164/2,164` 条 `original_row_sha256`、`original_batch_sha256`、`raw_response` 与 `77106/greedy/traces.jsonl` 完全对齐。 | `ifeval_protocol.py` 未把 Google `data/input_data.jsonl`（`67ffeee0...`）单独写入 `checker_sha256`（由 `b0_assets.checker` 与先前冻结核对覆盖）；`formal_panel.json`（`0e6b224a...`）未改动，改以旁路 `ifeval_protocol_id` 与 `ifeval_replay` 联动约束。 |
| **逐题随机状态隔离** | `ifeval_protocol.py`（`wrapper_sha256=9f6b714ee78b5fef5f7d5edf44227e89e830c7b0b09ae9d432f42f480e1f9c46`）经 `RLock` 与 `letter_state` 仅对 `1122`（第 `20` 题第 `2` 指令，`'#' >= 4`）、`1129`（第 `23` 题第 `1` 指令，`'!' >= 6`）将 `instructions.random` 临时替换为单次 `_Choice`，按大端 `SHA-256("4f8b1d34...|key")` 注入独立 `random.Random`，校验 `list(ascii_letters)` 及返回值 `'t'` / `'V'` 并在 `finally` 复原，不碰进程全局 `random`。对 `77106/base`（`541` 行）与 `77106/greedy`（`2,164` 行）独立复核：仅 `1122`（`t >= 4`）与 `1129`（`v >= 6`）按新字判分（`base` 变化 `0` 位，`greedy` 变化 `6` 位 / `4` 题且全部在 `{1122,1129}`），其余 `539/539` 与 `2,156/2,156` 逐位与 `first_verdict` 一致。 | 本机（Windows）无 `nltk`/`CASCADE_EVAL_TEST_ASSETS`，`pytest tests/test_ifeval_letters.py tests/test_eval_contract.py` 实测 `9 passed, 2 skipped`（`test_order_and_state` 与 `test_greedy_split_and_join` 跳过）；`e440-linux.json` 记录了现场环境（`Linux x86_64`, `CPython 3.11.18`, `nltk 3.9.1`, `langdetect 1.0.9`, `absl-py 2.2.2`, `immutabledict 4.2.1`）。本地另存的 `e440-local-{base,greedy}` 属非 Linux 诊断协议（`9473bc64...`），仅 `b26d7487...` 为正式 Linux 协议 ID。 |
| **来源与全量逐位重放** | `77106/e440-linux.json` 原始字节与规范 JSON 摘要均实测等于 `b26d74877a48553f7c7d5f1e91a23e14cfac3d633f1e38218e4f29720375f497`，且 `wrapper_sha256` 与 `32f5ce6:cascade/ifeval_protocol.py` 逐字节一致。`77106/base/summary.json`（实测 `f860cb95...`）与 `77106/greedy/summary.json`（实测 `948d9169...`）均内嵌一致的 `ifeval_protocol.json`、`traces_sha256`（`b422ce22...` / `8c27c4c2...`）、`ifeval_replay`（`schema=ifeval-replay-e440-v1`、`541`/`2164` 题、`834`/`3336` 指令）及每行 `raw_response_sha256`。`b0_production.py:export` 阻断 `EXPERIMENT` 走旧导出；`evaluate.py`、`eval_contract.py:read_parts`、`pilot_evidence.py:panel` 均强制 `require_protocol` + `verify_evidence` + 行级 `binding`。 | ① **`77106` 本地仅完成 `base`（`76450`）与 `B0 greedy`**：`B0 both`（含 `17,312` 条 `sample`）、正式 `S1/pi_1`、后续 Qwen 面板均未在 `77106` 落盘；② **`e0-rl-stack` 未自带 `26 x 26` 与 `literal` 诊断产出脚本**（归入 `cascade-analysis`）；③ `wrapper_sha256` 强绑定意味着今后任何修改 `cascade/ifeval_protocol.py` 都会使 `b26d7487...` 失效；④ `evaluate.py:140` 仅当 `ifeval` 在 `--benchmarks` 内时才验 `baseline["ifeval_protocol_id"]`（单纯 `math500` 分片在 `--reuse-panel` 合片时仍会由 `read_parts` 对 `ifeval` 补验，属低风险边界）。 |
| **`76564` 第 16 步诊断隔离** | `32cc7b4`（在 `32f5ce6` 之后落地）新增 `cascade/twin_eval.py` 与 `evaluate.py --twin`：限定 `twin in {"Full-1","Full-2"}`、`formal=False`、`step=16`、任务固定为 `["ifeval","math500"]`、输出固定为 `runs/diagnostic-76564-{Full-1,Full-2}`、绑定 `diagnostic_only=True` 与 `source_job="76564"`；锁死 `checkpoint-16.sha256`（`03ae5b55...`、`1149e240...`，与本地 `76564-checks/` 一致）及 `execution.json`（`resume=None`）；通过 `require_protocol` 强行对齐正式 `e440-linux.json`，且禁止不带 `--twin` 运行包含 `"twins"` 路径的适配器。 | ① `Full-1`/`Full-2` step-16 诊断评测结果尚未在本机/存档落地（`76564-checks/` 仅含每路 3 个元数据文件，无权重或 `traces.jsonl`）；② `twin_eval.py:32,74` 硬编码相对路径 `../v0-7a63719/runs/twins/...`（现场执行依赖对应目录结构）；③ 训练入口 `continuity.py:27` 对 `stage=="G0", domain=="if"` 仍返回 `False`，`train.py` CLI 仍未在代码层硬拒对 `76564` 续训（需靠运行纪律守住 `PLAN §5.2` 不新训/不续训约束）。 |

---

## 3. 未完成的分析端联验单列（`cascade-analysis` WIP，基于 `d542def`）

1. **当前工程与仓库状态（尚未交付定稿）：** `cascade-analysis` 工作区当前含 `14` 个已修改文件（含 `b0.py`、`e0.py`、`formal.py`、`records.py`、`s1.py`、`snapshots.py`、`report.py`、`figure.py`、`input.schema.json`、`docs/analysis.md` 等）及 `2` 个未跟踪新文件（`analysis/ifeval.py`、`analysis/test_ifeval.py`），**未提交，且尚未与真实 `S1 (pi_1)` / Stage-2 导出执行端到端联验**。
2. **本机只读单元测试现状：** 运行 `python -m unittest -q analysis.test_ifeval analysis.test_b0 analysis.test_downstream analysis.test_pilot_evidence`，**`29` 项测试通过**（在合成/模拟数据上验证了 `FORMAL_ID=b26d7487...`、`ROSTER_ID=608f0f28...`、`GREEDY_ORIGINALS=0f95c628...`、`twin` 与 `source_job=="76564"` 正式拒绝、`e440` KL 绑定一致、`B0/base` `--ifeval-rescore`）。（全库 `unittest discover` 此前超时中断，未纳入全量通过声明。）
3. **联验关键缺口（影响完整 `S1` 验收及下游 `PLAN §3` 兑现）：**
   - **`S1 >= 28/541` 与 Stage-2 仍缺 `676` (`26 x 26`) 和 `literal` 诊断：** `analysis/ifeval.py:227` 的 `alternatives()` 目前仅被 `analysis/b0.py` 用于 `B0`（`rescore` `greedy`/`both`）与 `base`（`76450`）；`analysis/s1.py`、`analysis/e0.py`、`analysis/report.py` 尚未接通 `S1 (pi_1) vs base 76450` 同一 `541` 题的 `+28` 净增核对、全部 `676` 组合门禁翻转计数，也未在 Stage-2 配对对比及 `bootstrap` 输出旁挂接 `676`/`literal` 敏感性。
   - **正式端到端回放待补：`77106/base`、`77106/greedy`、`B0 both`（`17,312` 条 sample）与真实 `S1/pi_1`、`76564` twin 仍需在 `cascade-analysis` 提交封版后完成正式只读消费联验**，确保正式主线（`EXPERIMENT`）绝不退回旧无版本 B0/eval 导出，且孪生结果始终无法进入正式汇总表。
