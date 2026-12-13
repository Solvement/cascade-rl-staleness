# 独立复审：Google `4f8b1d34` `LetterFrequencyChecker` 对 `1122` / `1129` 的随机替字母影响与评测重现性边界

- **核对依据（只读本地已固定材料）：**
  - Google `4f8b1d34ffe4f6440b4ed5a14af16b22699e8546` 官方严格评分器与数据：`e0-rl-stack/artifacts/raw/eval/scorers/instruction_following_eval/{evaluation_lib.py,instructions.py,instructions_registry.py,instructions_util.py,data/input_data.jsonl}`（字节哈希与 `formal_panel.json`、`cascade/b0_pins.json` 完全一致；其中 `ifeval.jsonl` 经逐条核对与 Google/NVIDIA `input_data.jsonl` 541 题完全相同）。
  - 工程侧与分析侧现行实现：`e0-rl-stack@{c3b0bc1,100d5bc}`（`cascade/b0_production.py`、`cascade/b0_assets.py`、`cascade/b0.py`、`cascade/evaluate.py`、`cascade/eval_contract.py`、`cascade/eval_backend.py`、`cascade/pilot_evidence.py`、`cascade/if_adapter.py`）、`cascade-analysis@d542def`（`analysis/b0.py`、`analysis/e0.py`、`analysis/panels.py`、`analysis/formal.py`、`analysis/snapshots.py`、`analysis/s1.py`）、`main@223f5d0`（`docs/plan/PLAN.md` v2.3）。
- **复审边界：** 不选具体随机种子，不重评正式数据，不修改规则或工程/分析/主线代码，不碰 HPC，不阻塞已完成交付的 A2（`72bd2c5`）。

---

## 1. 总结论

1. **`4f8b1d34` 行为实测确认：** 对照未改动的 Google `4f8b1d34` `instructions.py` 逐题扫描全部 `541` 条 `IFEval` 提示，**有且仅有 2 题**——`key 1122`（`letter="#"`）与 `key 1129`（`letter="!"`）——会在 `LetterFrequencyChecker.build_description()` 中触发 Python 全局 `random.choice(list(string.ascii_letters))` 并小写作 `'a'..'z'`（其余 `31` 条 `letter_frequency` 均给定英文字母，全部 `541` 题的 `check_following` 均不调 `random`，且 `langdetect` 已按 `DetectorFactory.seed = 0` 使用每次独立的局部 `random.Random()` 实例）。这与来信所报「`B0 SFT` 恰有 2 处（两位）出现重放差异、其余整题本批生成与规则均不变」在机制上严格吻合。
2. **预先随机状态确实不可用，原规则下三项正式通路均无法保证确定性重现：**
   - `cascade/b0_production.py`、`cascade/evaluate.py`、`cascade/eval_contract.py` 与 `cascade/pilot_evidence.py` 中 **从未调用 `random.seed(...)`**，亦未持久化每次抽出的 `self._letter` 或事前 `random.getstate()`，因此无法从既有 `correct`/`instruction_correct` 唯一反推原随机字母。
   - 区分环节看：**生成阶段（vLLM）与 `4f8b1d34` 判分互不调用，两题的随机判分分支亦不会改动已封存进批次文件或 `traces.jsonl` 的原始文本与 token ID（本地代码审查不外推、也不证明 GPU 重复重生成本身逐位确定）**；不可重现仅存在于未固定全局 `random` 的判分及重放校验链。按原规则（每次调用重跑未固定随机输入的 `4f8b1d34`）：
     - **固定 `B0` 导出必然偶发失败/不可原规则重现：** `b0_production.py:export -> load_batch -> validate_batch(..., scorer)` 必重算 `strict_decision`，只要 `1122`/`1129` 重抽字母翻转布尔位即报 `"Strict replay disagrees"` 阻断导出。
     - **`S1` 严格门槛在分片合片与 `P1->主冻结` 校验时会直接阻断，跨进程亦不可精确重判：** 若 `S1` 经 `--reuse-panel` 合并或进入 `freeze_balanced -> pilot_evidence.collect/panel`，重算 `strict_scorer` 碰到 `1122`/`1129` 翻转即分别抛出 `"Evaluation part failed input or score replay"` 或 `"row identity or score changed"`；即便 `S1` 单次全量跑完且暂未到主冻结，原规则下也无法在 `G3` 或事后审核中稳定重现该 `+5` 分值。（注：`S1` 训练期自身奖励走 `cascade/if_adapter.py:verify_letter_frequency` 的直查计次 `value.count(...)`，不经 `4f8b1d34`。）
     - **阶段二共用评测同样无法在原规则下重现：** `--reuse-panel` 合片（`read_parts`）、`P1->主协议冻结`（同时重检 `S1` 基准与 4 份 `P1` 面板共 `10` 个随机抽签位）以及 `G3` 确定性重判均会因 `1122`/`1129` 而失真或中断；且不同 `k`/不同步数进程抽中不同字母会直接向 `541` 题配对 `bootstrap` 注入额外判分噪音。
   - **当前状态边界（2026-12-13 研究端对齐 `e432`）：** 当前保持原判和原协议，不启动正式重评，等待主人决定。
3. **审查拟议补救方案（作为待主人决定前的预审边界，当前不启用）：**
   保留原未固定判分与重放失败日志只读存档；在不改动 `4f8b1d34` 四个 `.py` 与 `input_data.jsonl` 哈希的前提下，通过外层固定随机状态重评全部既有生成原文，并配套「全 26 字母枚举」与「字面 `'#'` / `'!'` 敏感性」报告，是兼顾原生成算力不浪费、官方脚本字节保真与 `B0`/`S1`/阶段二/`G3` 可复现性的合理路径——但其中具体随机输入由谁/何时冻结、全局顺序隔离方式及 `S1` 新口径生效权限属于**主人必须书面拍板的治理边界**。

---

## 2. `4f8b1d34` `LetterFrequencyChecker` 对 `1122` 与 `1129` 的核查事实

1. **源码触发条件（`4f8b1d34:instruction_following_eval/instructions.py:1316-1391`，SHA-256 `60e086f5...`）：**
   - `LetterFrequencyChecker.build_description` 第 `1337–1346` 行规定：
     `if not letter or len(letter) > 1 or ord(letter.lower()) < 97 or ord(letter.lower()) > 122: self._letter = random.choice(list(string.ascii_letters))`
     随后统一 `self._letter = self._letter.lower()`（`len(string.ascii_letters) == 52`，小写作 `26` 个字母等概 `2/52 = 1/26`）。
2. **对全集 541 题实测扫描结果（`input_data.jsonl` 逐题核对）：**
   - `keywords:letter_frequency` 共出现 `33` 次；其中 `31` 题给定 ASCII 小写字母 `a..z`，**仅 2 题落入 `ord < 97` 分支并修改 `random.getstate()`**：
     - **`key 1122`**：`['change_case:english_lowercase', 'keywords:letter_frequency']`，`kwargs[1] = {'let_relation': 'at least', 'letter': '#', 'let_frequency': 4}`（题面要求全小写且含至少 4 个 `#` 标签，`ord('#') == 35`）。
     - **`key 1129`**：`['keywords:letter_frequency', 'combination:repeat_prompt']`，`kwargs[0] = {'let_relation': 'at least', 'letter': '!', 'let_frequency': 6}`（题面要求含至少 6 个感叹号 `!` 并原样复述请求，且 `prompt_to_repeat` 文本内自带 1 个 `'!'`，`ord('!') == 33`）。
   - 其余 `36` 条出现参数规整的提示仅属 `keywords:forbidden_words` 与 `keywords:existence` 对词表的确定性 `sorted(...)`，无任何随机性。
   - **语义影响：** 这 `2` 题原本分别检验标点 `#`（`>= 4`）与 `!`（`>= 6`），在 `4f8b1d34` 中实测均变成了检验「随机抽中的 1 个英文字母出现次数分别 `>= 4` 或 `>= 6`」。对一段正常英文回复而言，高频字母（`e/t/a/o/i/n`）往往无需任何 `#` 或 `!` 即可满足，低频字母（`q/x/z/j`）则常不满足——等于在每一次判分时向这 `2` 题独立投掷一次 `26` 面骰子（单次最高影响 `2/541 ≈ 0.37 pp`；而在含 `SFT/RLHF/IFRL/MathRL` 各 `9` 次评测的 `B0` 中涉及 `72` 个单元，且在 `Stage 2` 541 题配对比较下会在跨臂、跨步之间切换判别规则）。

---

## 3. 原规则可重现性逐链核查（区分生成、判分与首判存证）

| 评估环节 | A. 生成（Generation） | B. 判分（Scoring） | C. 首判存证与原规则重现（First-pass Archival & Replay） |
|---|---|---|---|
| **固定 `B0` 导出**<br>（`b0_production.py`、`b0_assets.py`、`analysis/b0.py`） | vLLM 以 `seed in (1101..1108, None)`、固定 `prompt_token_ids` 生成；**不调用 Python `random` 或 `4f8b1d34`，且判分不改动已落盘的 `raw_response`、`response`、`response_token_ids`**（注：GPU 重复生成是否逐位一致不在此审计证明）。 | `score_batch` 调 `strict_decision`（`4f8b1d34`）。未设 `random.seed`，未记录抽中的字母与 `random.getstate()`。 | **原规则下无法重现且阻断导出：** `export()` 对每批必经 `load_batch(..., scorer)` -> `validate_batch(..., scorer)` 重判，命中 `1122`/`1129` 翻转即抛 `"Strict replay disagrees"` 中止。`analysis/b0.py` 仅读已导出的 `traces.jsonl` 与 `campaign.json` 布尔值，不自行重跑 `4f8b1d34`。 |
| **`S1` 严格门槛（`+5 pp`）**<br>（`evaluate.py`、`eval_contract.py`、`s1_source.py`、`pilot_evidence.py`、`analysis/s1.py`） | vLLM greedy (`seed=42, temp=0`) 生成文本写入 `traces.jsonl`；**生成逻辑不触碰 `4f8b1d34`，且两题判分分支不改动已封存文本与 token**（`S1` 训练自身走 `if_adapter.py` `value.count`，不经 `4f8b1d34`；不外推 GPU 重生成逐位确定）。 | `evaluate.py:score_response` 调未固定 `random` 的 `4f8b1d34` 打分，未存证首判字母或事前 `random` 状态。 | **分片合片与 `P1->主冻结` 阶段阻断，且原规则跨进程不可重现：** `analysis/s1.py`、`analysis/formal.py`、`analysis/e0.py` 只验输入 `Roster` 字节与已记录布尔/聚合计数，不重跑 Python 评分器；但工程端 `eval_contract.read_parts`（`--reuse-panel` 合片）与 `pilot_evidence.panel`（主协议冻结时复核 `S1 baseline`）均必重跑 `score_response`，一旦 `1122`/`1129` 翻转即直接报错拒绝；亦不满足 `G3` 对已存检查点精确重判的要求。 |
| **阶段二共用评测**<br>（`P1` 4 面板、`I1/I2/R` 16 步、`--reuse-panel`） | vLLM greedy (`seed=42, temp=0`) 生成文本入各 checkpoint 的 `traces.jsonl`；**与 `4f8b1d34` 判分正交、且判分分支不改写已封存文本与 token**（不外推 GPU 重生成逐位确定）。 | 凡含 `ifeval` 的评估（`S1`、全部 `P1` 4 端点、`I1/I2/R` 全部 `cadence`/`full` 点）均对 `1122`/`1129` 独立重抽字母。 | **原规则下既阻断又污染配对：** `eval_contract.read_parts` 阻断分片合片；`pilot_evidence.verify -> collect` 同时重判 `S1 baseline` + 4 个 `P1` step-48 面板（共 10 个随机位），任一翻转即阻断 `freeze_balanced`；跨臂 (`k=1` vs `k=8`) / 跨步抽中不同字母亦违背 `metrics.py:bootstrap` `541` 题同尺子配对前提与 `G3` 重判契约。 |

**结论：** 本地源码静态核查确认预先全局 `random` 状态在现有 `B0`/`S1`/阶段二代码路径中**均未固定也未落盘**。在无法从工程侧既有运行现场找出隐式固定机制或原始字母日志的前提下，原规则对已生成原文的首判无法可靠还原，也无法通过 `B0 export`、分片合片与 `P1->主冻结` 校验。

---

## 4. 拟议处置与敏感性方案审查

### 4.1 保留原判与不通过记录
- **必须原样只读封存：** 保留既有 `SFT` 等已写入批次文件中的首判布尔结果与全文、`B0 export` 重放失败报错（包括确认 `1122`/`1129` 之外其余批/题无差异的定位证据），以及任何曾运行过的 `S1`/评测首判档案；**禁止**在原文件原地覆盖或以新判分替换旧目录中的首次判定。

### 4.2 另立“统一固定随机输入封装的官方 `4f8b1d34` 评分器”重评全部原文
- **为何可行：** 三条通路中已经封存落盘的原始生成文本与 token（`raw_response` / `response`、`response_token_ids`）不受两题随机判分分支改动，并与后续规则判分正交（此处仅基于已存文本重评，不假定重复生成本身逐位一致）。在不改 `4f8b1d34` 任何源码字节（`formal_panel.json`、`b0_pins.json` 对 Google 4 个 `.py` 与 `input_data.jsonl` 哈希保持不动）时，若主人后续决定由外层提供确定随机输入，可令同一未修改评分器在基于既有文本的 `B0` 重放、`S1` 门槛、`--reuse-panel`、`pilot_evidence.collect` 与 `G3` 缓存重判中达到 100% 确定一致。
- **审稿指出的工程坑点（必须在实现前定死规则）：**
  1. **严禁仅做“进程启动前设置一次全局 `random.seed(...)`”：** 若只设一次进程种子，`B0` 按 4 阶段×9 评测扫描时同一 `key 1122`/`1129` 在不同阶段/不同 seed 下会消费不同次数的 PRNG；更危险的是 `b0_production.run` 断点续跑跳过已提交批次（不调 scorer），或者 `evaluate.py --reuse-panel` 按不同任务组合分片重跑时，后续题拿到的全局 `random` 流位置会发生偏移——仍会导致“分片顺序/断点重入前后判分不一致”。
  2. **应当要求按 `(key, instruction_index)` 局部隔离并恢复全局 RNG 状态：** 即在真正调用 `scorer.test_instruction_following_strict(...)` 之前保存 `saved = random.getstate()`，基于主人批准的固定契约和提示 `key`（或统一只读预计算固定状态）设定本次调用 RNG，并在 `finally` 还原 `random.setstate(saved)`。如此既不碰 `4f8b1d34` 源码字节，又完全免疫执行顺序、批次大小、分片组合、重入跳过与并发进程干扰。
  3. **全量统一口径与隔离导出：** 重评必须覆盖对比组内的**全部原文**（不可只重评失败的 2 题或仅改 `SFT`），输出至全新的导出目录与协议契约标识，禁止新旧判分版本混装对比。

### 4.3 逐字母（26 字母）+ 字面标点敏感性方案审查
- **逐字母全枚举（`a..z` 全部 `26` 个字母，共 `26` 组结果，用于 `1122` 与 `1129`）：**
  - 因 `4f8b1d34` 对 `1122`/`1129` 在 `a..z` 上严格等概抽样（`2/52 = 1/26`），对每条已生成文本遍历 `a..z` 能直接算出原随机分布的**精确均值（期望通过率 = 满足字母数 / 26）与极值边界 `[min, max]`**。
  - 这能彻底证明主固定随机输入方案未刻意挑拣有利字母（无 seed-shopping），也能直接检验 `B0` 偏差结论、`S1 >= +5` 门禁及 `Stage 2` 核心结果是否跨全部 `26` 个字母稳健。
- **字面标点敏感性（`response.lower().count('#') >= 4` 对应 `1122`；`response.lower().count('!') >= 6` 对应 `1129`）：**
  - 核对题面真实语义（`4` 个 `#` 标签、`6` 个 `!` 感叹号），可把 Google `4f8b1d34` 的字母 fallback bug 从真实字面遵循能力中剥离，作为独立敏感性列于旁侧分析。
  - **边界说明：** 因 `PLAN §5.1 B0` 参考数（`70.8 / 50.1 / 90.4 / 92.1`）及外部 `IFEval` 文献基线均来自未修复的 Google 原版逻辑，字面标点计数**只宜作为敏感性报告，不应未经主人书面变更而直接替换主“官方 `4f8b1d34` 评分器”口径**。

---

## 5. 需主人决定的边界与最小修订清单（本次不执行修改）

### 5.1 需主人书面拍板的决策边界
1. **主口径授权与随机输入确定性冻结方式：** 是否正式批准另立「保持 `4f8b1d34` 源码字节不变 + 外层固定随机输入」作为 `B0`、`S1` 与阶段二的统一正式重评与 `G3` 重现口径；并明确由主人事前书面指定/批准唯一的固定随机输入（或经批准的 `(key)` 派生规则，**严禁在看到重评分数后反选**），且要求按题隔离、恢复全局 RNG，不受批序与分片影响。
2. **历史原判归档与重评生效边界：** 确认原未固定 runs 的首判、重放失败日志原样保留作失败/审计记录（类比 `76343` / `76564`），新重评出口使用独立目录与新契约标识；并明确 `S1 >= +5 pp` 门禁（重评 base 与 `S1` 全部原文）直接以主人批准的新固定口径裁决，若处于 `~0.37 pp`（`<= 2/541`）边缘则以事先规定的 26 字母敏感情形规则处理。
3. **规则固定与敏感性边界：** 明确主体报告仍忠实使用未改代码的官方 `4f8b1d34` 口径以保持与文献/B0 参考可比性，「全 `26` 字母分布」与「字面 `'#'` / `'!'`」严格作为配套敏感性披露，不在未另行立项下直接修改 `instructions.py`。
4. **工程调查回退分支：** 仅在工程端查明并拿出客观证据证明原运行确实意外固定了可唯一复原的随机输入时再行比对；若确不可用，则全线按本新契约推进，不再反复尝试旧随机重放。

### 5.2 最小修订清单（仅拟定范围，待主人批准后实施）
- **`main`（`PLAN.md` & `CHANGELOG.md`）：** 记录 `4f8b1d34` `LetterFrequencyChecker` 对 `1122`（`#`）、`1129`（`!`）的随机替换实况及原重放失败存档政策；登记主人批准后的固定随机输入契约、全原文重评规则、26 字母与字面 `'#'`/`'!'` 敏感性要求，并同步更新 `G3` 确定性重判范围。
- **`e0-rl-stack`：**
  1. 在 `cascade/evaluate.py:score_response` 与 `cascade/b0_production.py:strict_decision` 共同调用的外层轻量封装中（保持 `formal_panel.json` / `b0_pins.json` 对 Google `4f8b1d34` 原文件哈希校验不变），在调用 `test_instruction_following_strict` 前后保存并恢复全局 `random.getstate()`，按主人批准规则注入仅依赖提示身份的固定 RNG 状态。
  2. 在 `b0` 协议、正式评测 `summary.json` / `traces.jsonl` 与 `eval_contract.py` 加入明确契约/封装版本标识，隔离新旧口径；提供只读离线脚本对既有原文分别生成新固定口径重评与 `26` 字母 / 字面 `'#'`/`'!'` 敏感性汇总，**不改写原首判记录、不重跑 GPU 生成**。
  3. 增加单元测试覆盖：`1122`/`1129` 在不同启动顺序、`B0 mock + export`、`--reuse-panel` 合片与 `pilot_evidence.panel` 下 100% 确定性通过并保持外部全局 `random` 状态不受污染。
- **`cascade-analysis`：**
  - 在 `analysis/b0.py`、`analysis/panels.py` 与 `analysis/formal.py` 核验新导出的判分契约标识，防止旧未固定随机首判文件与新固定重评导出跨阶段混用。
