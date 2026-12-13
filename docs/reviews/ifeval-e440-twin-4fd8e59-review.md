# 复核 `e432` / `e440` / `e443`、`main@4fd8e59` 与 `76564` Step-16 孪生评测边界及实施差异

- **接续基线与只读范围：** 接续 `review-plan-rl@4af298f`（`ifeval-4f8b1d34-letter-frequency-review.md`，不重做既有代码全面审计），仅核对新增业主拍板与研究端冻结输入：
  - `main@4fd8e59`：`docs/plan/PLAN.md`（§3 L101-106、§5.2 L237）、`docs/plan/CHANGELOG.md`（第 11–12 项）、`docs/plan/history/continuous-run-decision.md`、`docs/plan/history/ifeval-letters-twin-decision.md`。
  - 研究端附件：`research notes (not in repo)`（`e432`，`4,405 B`，实测 SHA-256 `e4ca5ed25d2b69d2568be3a3746f48d328ceab14fd76da7a7a5131df583f8af8`）与 `ifeval-e440-draws.json`（`e440`/`e443`，`1,746 B`，实测 SHA-256 `ee72239b9c2178ec7df32f87d6d1d5e1bf1100d3609addceb4d5842f1ec58686`）。
  - 本地已固定官方评分器与题库（`e0-rl-stack/artifacts/raw/eval/`）：`input_data.jsonl`（SHA-256 `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49`，`541` 题）、`ifeval.jsonl`（SHA-256 `e3da06a7d2b707305ffd8954407909e7a1a8aa7382bd4c0848fb5ab5ebcb20d3`，`541` 题且 `key` 顺序一致）、`instructions.py`（SHA-256 `60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf`）。
  - **代码对齐对照：** `e0-rl-stack@ad8ad60`、`cascade-analysis@d542def`（只读代码与契约，**未读取任何已有正式评测或 B0 批次分数输出**，不选字，不改其他分支/仓库，不碰 HPC）。

---

## 1. 总结论

1. **`e440` / `e443` 固定随机抽签经本机双版本 `CPython` 独立复算 100% 一致：** 从固定输入 `4f8b1d34ffe4f6440b4ed5a14af16b22699e8546|1122` 与 `|1129`（各 `45 B` ASCII，完全不依赖任何模型响应或分数）出发，在 `CPython 3.11.9` 与 `CPython 3.14.3` 上复算结果完全相同：`key 1122 -> 't'`（`raw='t'`）、`key 1129 -> 'v'`（`raw='V'`）。
2. **`26 x 26`、`S1 >= +5 pp` 门禁与边界数学全部核实：** 单题 `0.185 pp`，两题同模型至多 `0.370 pp`，两模型差至多 `0.739 pp`；`+5 pp` 门槛在 `541` 题下对应净增至少 `28` 题（`27/541 = 4.991%`，`28/541 = 5.176%`）；其余 `539` 题净差 `>= 30` 跨全部 `676` 组合必过、`<= 25` 必不过、`26..29` 为边界敏感区。同字跨模型共享仅消除独立抽签方差，不消除边界偏差，因此必须同时披露全部 `676` 组合与字面标点（`#` / `!`）敏感性。
3. **规则对齐总体可行，但当前落码前存在 4 项影响实施的关键差异与约束缺口：**（1）`main@4fd8e59` 尚未把 `e440`/`e443` 具体派生式、`(t, v)` 与配置哈希写入规范且仍引 `c3f431e`；（2）`e0-rl-stack@ad8ad60` 仅追加 `docs/g0/` 文档，评测/分析代码仍执行无固定种子的 `4f8b1d34` 与旧契约哈希 `0e6b224a...` / `cascade-b0-1`，直接改动会撞车或触发重放拒绝；（3）`PLAN.md §3` 重评清单未点名 `76564` step-16 孪生而 `e443` 将其纳入；（4）`train.py` + `continuity.py:27` 在 `stage=="G0", domain=="if"` 下并不硬性拒绝 `--resume`，`76564` 「不续训」需明确执行纪律及非 `--formal` 隔离执行路径。

---

## 2. 本地已固定输入核实 vs 待现场/运行时验证边界

| 核对项 | 本地已固定输入核实结论 | 待现场/运行时验证（当前不读取/未执行） |
|---|---|---|
| `e440`/`e443` 两键抽签与位置 | **已实证：** `input_data.jsonl` 与 `ifeval.jsonl` 共 `541` 题、`key` 序一致；`1122` 在 1-based 第 `20` 题第 `2` 条指令（前项 `change_case:english_lowercase`，kwargs `{}`），`1129` 在第 `23` 题第 `1` 条指令（后项 `combination:repeat_prompt`，待复述文本内含 `1` 个 `'!'`）。`45 B` 串经 SHA-256 与大端 `int.from_bytes` 注入 `random.Random(seed)` 与全局 `random.seed(seed)`，首抽均给出 `1122 -> 't'`、`1129 -> 'v'`（`CPython 3.11.9` 与 `3.14.3` 一致）。 | **待运行环境核对：** 实际生产重评容器（HPC / Burst）内的 Python 版本、`random.choice` 输出及冻结 `4f8b1d34` 四文件字节校验（即 `e443` 所列 `production_check`）。 |
| `4f8b1d34` 前序指令隔离性 | **已实证（源码 `instructions.py:1316-1391`）：** `1122` 前序指令 `change_case:english_lowercase` 与 `1129` 后序指令均不调用 `random`；两题 `let_frequency` 为 `4`/`6`、`let_relation` 为 `'at least'`，仅 L1343 消费 `1` 次随机且 `check_following` 先 `.lower()`。 | **待工程实装校验：** 无论批序、`--reuse-panel` 分片或 B0 跳过已写批次，外层仍须按题保存并恢复 `random.getstate()`/`setstate()`。 |
| `B0 76368` SFT 首判声明（`e4ca5ed2` L9） | `ad8ad60:docs/g0/production.md` 记有 `541` 行、`504` 条 `EOS 151645` 结束、`37` 条触上下文上限；`541` 题结构与 `1122`/`1129` 双约束属性已在本地确认。 | **待档案核对：** `e4ca5ed2` L9 所称「原 `B0 SFT` 批在 `1122`/`1129` 上均有另一约束未通过、改字仅翻 instruction 位而未翻 prompt 总分」属于研究端/生产日志汇报；本复审严守不读存档分数原则，**未**打开 B0 批次作案底验证，保留原判与失败记录待独立重放/导出核对。 |
| 全量原响应重评与孪生 `checkpoint-16` | 本地规则与代码口径已核对完毕。 | **待离线执行：** 基于已保存原始响应生成新口径 `B0`、`76450`、`S1`/`pi_1`、后续 Qwen 正式输出、`26 x 26`、`literal` 及 `76564` `Full-1`/`Full-2` step-16 诊断评测（无任何正式得分读取或选字）。 |

### 关键复算明细与门禁边界核对

- **双键复算：**
  - `1122`：输入 `4f8b1d34ffe4f6440b4ed5a14af16b22699e8546|1122`（`45 B`）-> SHA-256 `a79b6f3121155483a6e5ffde4d84352990a0d75856f252ee6faa407982e016ae` -> `raw_choice = 't'` -> **`'t'`**。
  - `1129`：输入 `4f8b1d34ffe4f6440b4ed5a14af16b22699e8546|1129`（`45 B`）-> SHA-256 `3312a0b697ae7bc6a3d075b010769d93dfb1167688416ca56ba382a7f642d65f` -> `raw_choice = 'V'` -> **`'v'`**。
- **定量界线（均在 `541` 题上复算通过）：**
  - `1/541 = 0.18484 pp`（`0.185 pp`）；`2/541 = 0.36969 pp`（`0.370 pp`）；`4/541 = 0.73937 pp`（`<= 0.739 pp`）。
  - `S1 >= +5 pp` 门禁：`ceil(0.05 * 541) = 28` 题（`27/541 = 4.991% < 5%`，`28/541 = 5.176% >= 5%`；例示基座 `372/541 = 68.762%` 时，`399/541 = 73.752%` 得 `+4.991 pp` 不通过、`400/541 = 73.937%` 得 `+5.176 pp` 通过）。其余 `539` 题确定差值若 `>= 30` 则最坏 `-2` 仍有 `>= 28` 必过，若 `<= 25` 则最好 `+2` 仍仅 `<= 27` 必不过，`26..29` 视 `(1122, 1129)` 配对而定。
  - 诊断完整性：`26 x 26 = 676` 联合字母枚举（每键跨模型/阶段/种子/重复采样/分片共享同字）补足了 `4af298f` 中仅按单键提「26 组」的交叉组合覆盖；与字面 `'#'`（`>= 4`）、`'!'`（`>= 6`）均只作配套敏感性披露，不替代 `(t, v)` 主口径，也不得用于重抽、删题或择优。

---

## 3. 影响当前实施的差异与待对齐事项

### 3.1 `main@4fd8e59` 与研究端文档（`e432` / `e440` / `e443`）
1. **固定输入细则与哈希尚未回写至 `main`：** `main@4fd8e59`（`PLAN.md §3`、`history/ifeval-letters-twin-decision.md`）仅写「由事前固定、结果无关的随机输入确定两键字母，写入评分配置并哈希」，未登记具体规则 `SHA-256("4f8b1d34...|key")`、成品字母 `1122='t' / 1129='v'` 或配置哈希 `ee72239b...` / 工程配置文件哈希，且引用仍停在旧提交 `c3f431e`（未更新至 `4af298f` 及 `e440`/`e443`）。**要求：** 工程端在评分配置冻结写入后，由 `main` 回补具体规则来源、配置 SHA-256 及版本标识，避免「配置与计划各写一份」。
2. **Step-16 孪生重评纳入范围的表述差异：** `PLAN.md §3` 重评列表写 `B0, base 76450, S1/pi_1 and all later Qwen runs`，未提及 `76564` 孪生；`ifeval-e440-draws.json` 则写明 `including both step-16 diagnostic twins`。直接用 `(t, v)` 固定抽签评测 `76564` `Full-1`/`Full-2` `checkpoint-16` 有利于消除该两组自身 IFEval 随机噪音，但**必须**以 `diagnostic_only` 严格隔离，不得因同用 `e440` 配置而并入 `S1`/`Stage-2` 正式表。
3. **`ifeval-letters-pending.md`（`e4ca5ed2`）状态已过期但仍为被哈希依据：** 文档标题仍标 `PENDING OWNER DECISION`；因其 SHA-256 已被 `ifeval-e440-draws.json`（`rule_document_sha256`）锁死，应保持该旧文件只读不动，仅在后续索引或实施说明中标明决策状态已由 `main@4fd8e59` 与 `e443` 生效。

### 3.2 `e0-rl-stack@ad8ad60` 与 `cascade-analysis@d542def` 工程对齐差异
1. **目前代码中尚无 `e440` 固定随机实现：** `ad8ad60` 仅更新 `docs/g0/` 文档；现行 `cascade/b0_production.py:42-50`（`strict_decision`）与 `cascade/evaluate.py:56-64`（`score_response`）仍直接调用无种子全局 `random` 的 `4f8b1d34`。实施时须保持 `formal_panel.json` / `b0_pins.json` 对 `4f8b1d34` 原四文件及 `input_data.jsonl` 字节零修改，在外层按单题保存并恢复 `random.getstate()`/`setstate()` 仅对 `1122`/`1129` 注入 `e440` 种子（不可仅在进程启动时 `random.seed(...)` 一次，否则 `b0_production.run` 断点续跑跳过已有批次与 `--reuse-panel` 分片合片会改变流位置）。
2. **协议哈希碰撞与原文件禁改约束（最容易出 Bug 处）：**
   - `cascade/eval_contract.py`（`FROZEN = formal_panel.json`、`panel_contract_id`、`schema="cascade-eval-v2.1"`）、`cascade/b0_assets.py`（`protocol` schema `"cascade-b0-1"`、`campaign_id`）与 `cascade-analysis/analysis/panels.py`（L10-15 **硬编码**旧 `panel_contract_id = 0e6b224a828923e7cbfadf865d8c1a85281f6a54db1324109a14878fda555602`）及 `analysis/b0.py`（`"cascade-b0-1"`）当前**均未包含** `1122`/`1129` 固定抽签配置哈希。
   - 若直接修改 `score_response`/`strict_decision` 而不升级契约标识并令 `cascade-analysis` 校对新标识，则：① 旧未固定随机导出文件与新 `(t, v)` 重评导出将在同 schema 下混读；② `b0_production.py`（`open_campaign` / `commit_file` / `load_batch` L152 `"Strict replay disagrees"`）、`eval_contract.read_parts`（L98）与 `pilot_evidence.panel`（L79）也会直接阻断或报错。
   - **正确实施边界：** 保留原有 `work` 批次、`B0` 首判失败日志及原有 `76450`/`S1` 首次输出原样只读封存；离线重评必须读取原输出文本（`raw_response` / `response`、`response_token_ids` 校验不变）并写入**新目录与新协议/评分配置哈希标识**；`26 x 26` 与 `literal` 结果单独落盘为诊断产物，禁止 `analysis/panels.py` / `analysis/formal.py` 误认作主判分输入；`cascade-analysis` 对 `B0`（含 4 阶段×8 种子与 paired transitions）、`S1 +5`、`P1` 与后续 Stage-2 `541` 题同步 `bootstrap` 必须强制校验该新配置哈希已生效。

### 3.3 `76564` `Full-1`/`Full-2` Step-16 孪生评测隔离与防续训约束
1. **必须走非 `--formal` 诊断通道（现行保护有效，不可放宽）：** `e0-rl-stack/cascade/evaluate.py --formal` 调用 `eval_contract.verify_inputs`（拒绝 `stage="G0"`，且 `(step == 0) == (stage == "S1")`）与 `continuity.evaluation_identity`（要求 `e401` Stage-2 注册记录）；`cascade-analysis/analysis/panels.py` 与 `formal.py:source_join` 均禁止 `diagnostic_only=True` 与非 `P1..R` 的 `step=16`。因此 `76564` `Full-1`/`Full-2` 评估既有的 `checkpoint-16` 时**只能**运行无 `--formal` 的 `cascade.evaluate`（生成 `formal=False, panel_role="diagnostic"`），并将其输出隔离于 `runs/` 与正式面板目录外，**禁止**修改 `eval_contract.py` 或 `panels.py` 去放行 `76564` `step=16`；报告仅陈述早期分叉，不外推终点噪音，不参与任何正式比较、选模或调参。
2. **`train.py` CLI 尚未对 `G0 + if` 硬禁 `--resume`（关键代码缺口）：** 实查 `e0-rl-stack/cascade/continuity.py:27`，`continuous(args)` 仅对 `stage in ("P1", "I1", "I2", "R")` 或 `stage == "G0" and domain == "math"` 返回 `True`，对 `stage == "G0", domain == "if"` 返回 `False`。这意味着 `train.py:636-637` 对 pre-`e401` 的 `76564` `G0+if` 检查点在程序层面上**并不阻止 `--resume`**；「不新训、不从 `checkpoint-16` 续训」当前依赖 `PLAN.md §5.2` 规范约束与作业提交零动作纪律执行，任何脚本/提交命令均须严防触发续训。
