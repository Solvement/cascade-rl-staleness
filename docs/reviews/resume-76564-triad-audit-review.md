# 独立复审：76564 三路终态、首差与候选 A/B 适用条件（接续 953b537）

- **复审对象：** `e0-rl-stack@6b0d017`（`docs/g0/production.md`、`docs/g0/76564-comparison.json`、`docs/g0/76564-observed.json`、`docs/g0/76595-first8.json`、`docs/plan/LEDGER.md`、`hpc/twin_observed.py`）及诊断源码 `7a63719`（`cascade/train.py`、`cascade/v0_cleanup.py`、`hpc/resume_probe.py`、`hpc/twin_check.py`）。
- **对照基准：** Researcher 主目录 `research/neurips2026/cascade/76564-comparison.json` 与 `resume-76564-pending.md`、`main@6cb8c87`（`PLAN.md` v2.3、`history/launch-contract.md`）、本分支原审 `ce0b45d` 与 `953b537`。
- **字节校验：** `6b0d017:docs/g0/76564-comparison.json` 与 Researcher 主目录文件**原字节完全一致**（无 Git 换行转换；均长 `13,116` 字节，SHA-256 = `9a9c54ed48638a6e8a3475ca9aef24be7563ed64bae48747d67b6ed1141e41f3`）；`76564-observed.json`（`18,499` 字节，SHA-256 = `c783feeda140c66bd3600d2b541379463b7acc27762b72fd9e41f0db36711ff6`）内 `comparison_sha256` 一致匹配；`resume-76564-pending.md` 哈希仍为 `c5eebed6fbc42bde416b5281870e1f0a6c5f1f2d099b9e76775bf3ae23081f91`。

---

## 1. 总结论

1. **原严格标准（`PLAN v2.3` + `ce0b45d` + CPU 逐位等价基线）：FAIL / 保持 `P1` 暂停。** `76564` 两条归档比较均明确为 `"exact": false`：不中断孪生对照 `Full-1` vs `Full-2` 自第 4 步出现梯度范数偏移并自第 5 步起文本/奖励分叉；同源恢复对照 `Full-1` vs `Resume-8` 虽在第 9 步采样前全状态与第 9 步自身完全一致，仍于第 10 步起出现同量级梯度范数偏移并自第 11 步分叉。
2. **候选 A 适用条件评估（假设主人另行书面批准且正式运行仅连续不拼接）：目前尚未满足立即放行条件，存在 4 项现阶段可操作硬阻断 + 2 项须在 `76595` 冻结后的 `k=8` G0 实测条件。**
   - `76564` 的 `0/1,024` 与 `0/512` 题序/种子/复判零错配及 `Resume-8` 10/10 采样前状态全同，加之 `7a63719` 清理补丁清洁退出与分区 `MaxTime=UNLIMITED` 记录，**支持从原则上继续推进候选 A 设计评估**；
   - 但**不得把第 4 步 / 第 10 步首个可见 `grad_norm` 差异直接等同于“已定位的纯硬件随机性根因”**（更不能据此反设数值容差），**且 Stage-2 代码与分析当前仍允许 `--resume`**、**`76595` 尚未完赛冻结 $\pi_1$**。必须先完成零采样固定批梯度复现自检与（若选 A 时的）禁恢复/协议改写，再随 `76595` 与 `k=8` G0 闭合，不可逆向设置循环准入条件。

---

## 2. 两组对比独立复算与核对

两份 `metrics`/`comparison`/`observed` 记录均覆盖在 `max_steps=96` 日程下于第 16 步洁净截断的诊断前缀（每步 `batch=8 × 8 = 64` 条，而非完整 96 步）。

| 核对维度 | `Full-1` vs `Full-2`（步骤 `1–16`，分母 `1,024`） | `Full-1` vs `Resume-8`（步骤 `9–16`，分母 `512`；`1–8` 复制验证全同） |
| :--- | :--- | :--- |
| **第 9 步前加载/存档态** | `checkpoint-8` 与 `pre9`：`adapter=False, optimizer=False, policy=False`（已受步 4–8 更新分化影响）；`scheduler/rollout/prompt/python/numpy/cpu/cuda = True` | `restored`（3 路 8/8 `=True`）、`checkpoints["8"]`（5/5 `=True`）、`pre9`（`adapter/optimizer/policy/scheduler/rollout/prompt/python/numpy/cpu/cuda` **10/10 全 `True`**） |
| **输入、种子、复判控制** | `prompts = 0 / 1,024`；`seeds = 0 / 1,024`；`same_text_different_reward = 0 / 1,024` | `prompts = 0 / 512`；`seeds = 0 / 512`；`same_text_different_reward = 0 / 512` |
| **完全一致前缀** | **步骤 1–3**：全部跟踪指标、`grad_norm`（`0.8961755633354187`, `0.24921879172325134`, `0.12282022833824158`）、token、文本、奖励全同 | **步骤 9**：全部跟踪指标、`grad_norm`（`0.2598033547401428`）、token、文本、奖励、截断标记全同（`metrics=[]`） |
| **首个可见训练差异** | **第 4 步（仅 `grad_norm`）**：`0.3127823770046234` vs `0.3127928674221039`（`Δ ≈ 1.049e-5`），`trace=["grad_norm"]`，其余观测指标与 `0/64` 样本均无差异 | **第 10 步（仅 `grad_norm`）**：`0.22040699422359467` vs `0.22039419412612915`（`Δ ≈ 1.280e-5`），`trace=["grad_norm"]`，其余观测指标与 `0/64` 样本均无差异 |
| **首个生成分叉** | **第 5 步**：`exposure 265, offset 12`（`36/64` token/文本、`3/64` 奖励、`2/64` 截断标记不同；对应提案所述前瞻步 5 奖励和 `38/39` 分叉） | **第 11 步**：`exposure 640, offset 116`（`17/64` token/文本、`3/64` 奖励、`0/64` 截断标记不同） |
| **全程累计差异（独立加总）** | `tokens = 443 / 1,024`；`texts = 443 / 1,024`；`rewards = 39 / 1,024`；`flags = 19 / 1,024`；第 16 步 `adapter=False, optimizer.pt=False` | `tokens = 192 / 512`；`texts = 192 / 512`；`rewards = 13 / 512`；`flags = 11 / 512`；第 16 步 `adapter=False, optimizer.pt=False` |

- **`76595-first8.json` 独立复算一致：** 8 步更新 `step_sum_s = 629.3095 s`（均值 `78.6637 s`、中位 `83.9287 s`），`reward_sum = 260 / 512`，`active_groups = 17 / 64`（第 8 步为 `0`），`same_rule_mismatches = 0`，`reference_verified = True`（`max_error = 0.0`），740 次 ~1Hz 设备读数峰值 `17,012 MiB`（`peak_allocated = 17.56 GiB`、`peak_reserved = 18.22 GiB`），盲审 `49/50`（`[[21,0],[1,28]]`），postscript 局部敏感性 `14/16`、`active 17->16`。

---

## 3. 事实边界：可证事实 vs 汇总自报 vs 未观测项

| 类别 | 具体内容 |
| :--- | :--- |
| **本地可证事实（Git 对象/原文件）** | 两份 JSON 摘要内部加总与 `comparison_sha256` 自洽、`Full-1/2` 与 `Resume-8` 的步骤/分母/首差/零输入错配计数、`7a63719` `pin_callbacks` 与 `hpc/resume_probe.py` 状态哈希/`request_seed` 记录源码、`6b0d017` Stage-2 仍允许 `--resume` 的控制流、及 `76595` 前 8 步指标自洽性。 |
| **汇总自报（依赖未入库的私有运行现场）** | 对应 `76564-observed.json` 中 70 个私有文件的原始字节（`metrics.jsonl`、`requests-*.jsonl`、`reward_samples.jsonl`、`before-rollout.json`、`execution.json`）；`production.md` 与 `LEDGER.md` 所记 `76564` 四个子进程（`v0_lifetime` 与三路前缀）均以 `rc=0` 洁净关闭 2 个 V0 池且 `sacct` `COMPLETED 0:0`（3,356 s，注意 `twin_check.py:30` 仅核对 `execution.json=="complete"`，未代码校验 `sacct`）；步 5 原始标量 `reward_sum` `38/39`（归档中只保留差异条数 `3`）；`76595` 私密 50 题盲审内容与 1Hz GPU 采集区间结尾（`05:02:24.608` 早于存档目录时间 `05:02:25.399`）。 |
| **尚未观测/未测项** | 1. **步 17–96 全程连续对比**（诊断止于步 16）。<br>2. **第 4 步与第 10 步为何仅 `grad_norm` 首现分歧的底层算子原因**：`dapo_loss`/`loss`/`entropy`/`dapo_tokens` 在步 4 与步 10 均全同而 `grad_norm` 首现 `~1e-5` 差，既可能源自 BF16/FlashAttention 反向非结合性，亦不能仅凭汇总排除同步或内核状态微扰；尚缺 **vLLM 内部/CUDA workspace 审计** 及 **步 1–4 隔离固定微批反向重复测试**。<br>3. **`76595` 完整 96 步结果**（`LEDGER.md` 于 `05:20:42 UTC` 仅显示 `RUNNING`，`sacct` 终态、`merge.json`、`+5` 门禁、参考测试与 KL 均待完成）。<br>4. **`k=8` / `b_S2=8` 144 步实测墙钟、抢占概率与 `k=8` 浪间状态对比**。 |

---

## 4. 受控环节缺陷审计与下一步最小必要核查

1. **受控输入、生成种子、状态加载、规则打分审计结果：**
   - **输入、种子与打分无异常迹象：** `EpochRepeatSampler`、`set_seed(100)`、`_request_seed` 与 `probe` 记录证明两路全程 `prompts=0`、`seeds=0` 错配，`score_if` 确定性复判 `same_text_different_reward=0`。
   - **状态加载（`k=1` 步 8 边界）：** `Resume-8` 恢复后步 9 采样前 `10/10` 校验全同、且整个第 9 步保持零差异；`k=1` 下 `cascade_rollout.pt["buffer"]=None` 亦已对齐。**未暴露恢复游标损坏**；但 `k=8` 含在途 rollout buffer 的恢复路径未在此实验覆盖（`ce0b45d §5`）。
   - **关键严谨性警示（勿把表象当根因）：** 第 4 步（`Full-1` vs `Full-2`）和第 10 步（`Full-1` vs `Resume-8`）均表现为“此前步骤全同 $\rightarrow$ 本步前向 `loss`/`dapo_loss` 全同 $\rightarrow$ 仅 `grad_norm` 相差 `~1e-5` $\rightarrow$ 下一步 rollout token 首分叉”。这只定位了**最早可观测到的数值日志表征**，**并未证明其内部物理成因**（未区分反向 BF16 归约随机性 vs LoRA/通信/内存状态隐性污染），因此**严禁据此声明 `Full-1/2` 只差浮点噪音或反设容差**。
2. **下一步最小必要因果核查（无须再跑 3 路 16 步）：**
   - 对已知首差步（例如用**确定性合成/隔离微批**或在隔离单步重复同一批输入连续前向+反向+`clip_grad_norm_` 多次，不经 `vLLM`）：
     1. 若固定相同输入+权重的同进程/同环境两次**单纯前向+反向**本身即产生 `~1e-5` `grad_norm` 差异（且在开启确定性内核对照后归零），则实证了差异确属 PyTorch/BF16 GPU 反向计算非确定性而非训练状态泄漏；
     2. 若单纯前向+反向完全确定（差 `=0`）而仅经由完整 `_score_rollout -> sleep/wake -> update` 在第 4 步才漂移，则必须进一步追查 `vLLM` / `weight_sync` / 显存对齐问题，**不可直接跳过走候选 A**。

---

## 5. 候选 A 可操作硬阻断、阶段解耦与 `G3` 实际要求

1. **若主人拟另行批准候选 A（正式仅连续不拼接），现有证据与代码尚存四项硬阻断：**
   - **阻断 A1（现阶段可查）：完成上述第 4 步 `grad_norm` 最小固定微批因果核查**，排除代码/同步/状态缺陷，仅把确认的纯硬件非结合性作为采纳前置依据（不得作后验容差）。
   - **阻断 A2（现阶段可执行工程修补）：在 Stage-2 代码与 `cascade-analysis` 中硬性禁用 `--resume` 与多段拼接。** 目前仅 `cascade/s1_source.py:76` 对 `S1` 强制 `event["resume"] is None`；`6b0d017:cascade/train.py:710,748-758`、`cascade/protocol.py` 及 `c0f551f:analysis/e0.py:232-239` 仍允许 Stage-2 运行使用 `--resume`。若启用候选 A，Stage-2 必须强制 `resume is None` 且 `events.jsonl` 仅限单次连续启动（只允许进 `.batch` 前的 Slurm `REQUEUED`），并一并补齐 `7952853` 指出的分析侧下游 `s1_source_id` 校验。
   - **阻断 A3（现阶段在跑）：等待 `76595` 完成 96 步、洁净退出与 `S1` 全套门槛。** `76595` 在 `05:20:42 UTC` 仍在运行，且 `S1` 本身已遵循 `resume=None`；须待其完赛、合并、通过 `ReferenceProbe`、`>= +5` IFEval、双域 KL 银行及外部锚定 `CASCADE_S1_SOURCE_ID_FILE`。
   - **阻断 A4（治理手续）：主人基于实证正式书面修订 `PLAN v2.3`**（废除 Stage-2 `--resume`、明确技术失败原起点整次首有效重跑规则、修订 `G3` 口径）。
2. **现阶段能查 vs 仅 `k=8` G0 诊断后可查（严防循环准入）：**
   - **现阶段能查：** 固定微批反向确定性排查（A1）；Stage-2 禁恢复与分析契约修订准备（A2，主人批准后生效）；等待 `76595` 收口与 `+5` 门禁（A3）。
   - **仅 `pi_1` 冻结后随 `k=8` G0 诊断可查（不可提前作为 `S1` 或方案讨论的前置条件）：**
     1. 实测 `b_S2=8` 两波（`k=8`）显存峰值（`<= 90%`）、DAPO `lag 0..7` 比率、50 题数学盲审，以及由 `S1`/`G0` 实测步时推算的 `144` 步连续运行墙钟风险与 `k=1` vs `k=8` 单次运行耗时差；
     2. 结合实测单次时长与现场队列抢占观测，确认无恢复全跑是否威胁 `12/18` 工期或导致按 $k$ 不对称的超时重试（**注意：`LEDGER.md` 所记只读分区及关联/QOS 查询显示 `MaxTime=UNLIMITED`、`MaxWall` 为空，仅说明未发现统一 6h 硬配置墙，绝不代表实际无抢占或可代替 `G0` 连续时长实测**）；
     3. **若决定采取候选 A，则不应在 G0 强索 `k=8` 断点续训通过测试**（正式链路已禁 `--resume`，否则构成与候选 A 自相矛盾的循环门禁）。
3. **`G3`（12/20 洁净检出复现）的实际要求：**
   - `PLAN v2.3 §5.2` 与 `project3.pdf` 要求从全新洁净代码检出重建环境并重现**至少一项主要结论**，重点在于**端到端可复现仓库、冻结契约、数据/权重哈希、独立重跑主链路与统计结论一致性**，原计划并未强制写明 GPU 训练必须实现全步序逐位等价。
   - 在 `76564` 已证实同卡同种子存在 `~1e-5` 初发梯度分歧进而轨迹分叉的条件下：如果采用候选 A，**必须在 `PLAN` / `README` / `G3` 验收标准与论文中明确改写 `G3` 判据**：(1) **强精确复现项**保留给缓存与确定性环节（`cascade-analysis` 统计/图表导出、`eval/kl` 对已存检查点的重评、`ReferenceProbe` 及提示流/配置校验 100% 一致）；(2) **从零重训项**核验相同代码、种子、数据流、洁净退出与结论量级/方向落在实测随机分布区间内，而非逐 token 相同，并如实附上 `76564` 的连续不可逐位复现测量作为背景依据。
