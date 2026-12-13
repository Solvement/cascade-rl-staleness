# Post-74989 工程接续方案短评（对照 PLAN-v2.1 / launch-contract / e0-rl-stack@347bf6f）

**评审基准**：`PLAN-v2.1.md`（`d197fb2`）、`launch-contract.md`（`4f16661`）、工程快照 `e0-rl-stack@347bf6f` 及 `74989` 现场记录。  
**总原则**：只评审不改动工程/HPC；先给出可操作的分阶段结论，再列停机条件、防污染隔离、P1 前必测门槛与最小修正。

---

## 一、分阶段可执行结论（Actionable Staged Verdicts）

| 审查项 | 结论 | 放行条件 / 核心依据 |
| :--- | :--- | :--- |
| **1. `_make_vllm` 种子修复** | **GO（需补单测）** | `347bf6f:cascade/train.py#L143-L157` 对 `LLM(distributed_executor_backend="external_launcher", ...)` 确实漏传 `seed`，直接导致 `74989` `k1 rc=1`。必须显式传整型 `seed=int(self.args.seed)`（严禁用 `if seed:` 判真，确保 `0` 生效），并用替身单测覆盖 `42 / 100 / 0` 与重启流一致性后放行。 |
| **2. 有界重排（6h 上限 / 120 GPU-min 失败配置上限）** | **GO WITH GUARD CONDITIONS** | 现行 `347bf6f:hpc/guard.sh#L28-L31` 与 `hpc/g0_segment.py#L216` “一次 `PENDING/restarts>0` 即取消”在当前 Burst 上电故障率下不可用（历史 `51` 次尝试中 `5,312 s` 为配置失败）。单作业 `6h` 首 batch 等待 + `120 GPU-min` 配置失败上限方向正确，但必须补充**全活动总配置失败熔断**与**禁止对已进 batch 的确定性/OOM 错误重排**。 |
| **3. 双卡 `--test-only` 与 L4 离线配置** | **GO** | `c24m170-a100-2 --gres=gpu:2 --test-only` 为零计费只读调度试算；`L4` 仅保留离线配置不提交，符合现行配额与权限约束。 |
| **4. 将 G0 实测嵌入受保护的 `k=1, b=8` S1** | **CONDITIONAL / REVISE（不得替代 `k=8` G0，且须改查点周期）** | **重大协议冲突与修正**：(a) 违反 `launch-contract.md`“先完成 G0 容量/产率/总预算对账再启 S1”，且将保存周期写为 `10`（不整除 `96`，也违背 `v2.1` 及 `hpc/submit.sh#L40` 的 `--save-steps 8`）；(b) **可作为务实过渡放行 `S1` 本身的唯一前提**：`S1` 产出全局唯一共享冻结基座 `pi_stage1`，先跑通 `b_S1=8` 不会污染 Stage-2 同 `b` 对比——但必须改为 **先跑至第 8 步设门禁停机/核验（Step-8 Gate）再续跑至 96 步**，检查点严格 `--save-steps 8`，且 **绝对不能免除 P1 前的 `k=8` G0 与 MATH 产率验证**。 |
| **5. 独立四阶段 8B `greedy` IFEval 基线（B0）** | **GO（强制指定入口与防混用）** | `347bf6f:cascade/b0_production.py` 含 `fix_native_eos`（修复 vLLM `0.8.5` V0 `SFT` 将 `PAD` 误作第二终止符的缺陷）、分片校验与 `.b0.lock` 原子提交，且 `export` 严格校验 `sample=17312`、`greedy=2164`，不会把 greedy 混作 `avg@8`。`74989` 在 8B 32 题独立计时已达 `37,108 MiB`（超 `90%` 线），故须逐阶段核对 `kv_cache_token_capacity >= 32768` 与显存余量，并通过 `cascade.b0_production` 运行，与 `S1` 隔离锁与目录；若 `cs_gy_6923-2026fa` 并发受限则串行执行。 |

---

## 二、必要停机条件（Stop / Halt Conditions）

1. **前置核账停机**：`sacct -D` 未拿到 `74989` 与 `74986` 终态、未确认当前用户无其他活动/重复作业、或 `sshare` 可用余额不足以覆盖当次提交+重排余量时，禁止任何 GPU 提交。
2. **作业级与全局级重排熔断**：
   - **单作业触发即停**：自首次 `sbatch` 起距首次进 batch 超 `6 小时`，或单作业累计失败配置达 `120 GPU-min`（含 `CONFIGURING`/`REQUEUED` 墙钟计时与 `74419` 式 `0s` 折叠行修正，提前预留 `scancel` 延迟余量），任一先到即停止该作业并上报，禁止二次 `sbatch`。
   - **全局配置烧卡熔断（新增必备）**：单作业 `120 GPU-min`（2h）若允许多作业独立消耗会放大无效开销；当跨作业累计失败配置达到 **20 A100-h（1,200 GPU-min）** 或超出剩余课程配额 **15%** 时，暂停一切新 GPU 提交并回报研究端。
   - **批次内错误禁止重排（新增必备）**：一旦已进入 `.batch`（出现 `logs/<jobid>.out` 且 `rc != 0`，或发生 CUDA OOM、`KeyError`/`ValueError`、权重/EOS 校验失败），必须立即停机上报，**绝不允许 Slurm 重排重跑确定性代码/配置错误**。
3. **`S1` 早停门禁（Step-8 Gate）**：禁止直接盲跑满 `96` 步。第 1–8 步任一异常立即停机：CUDA 失败、非有限值（NaN/Inf）、首个真实优化步未完成、组内 8 条补全不完整（`group_size != 8`）、奖励全零/格式异常/50 条人工核对不通过，或峰值显存超 **90%（> 36,864 MiB）** 且无法安全收敛。
4. **`B0` 停机条件**：`SFT/RLHF/IFRL/MathRL` 任一阶段出现非预期模板/权重哈希漂移、`fix_native_eos` 未生效（`eos_token_id` 含 `PAD`）、`kv_cache_token_capacity` 不足报错或 OOM，或预测样本触发非空/重复校验异常时，立即停止该阶段。

---

## 三、如何避免未经验证的 `b` 与检查点恢复污染实验对照

1. **把 `b_S1 = 8` 严格限定在共享 Stage-1，不推翻 Stage-2 `b` 选择**：
   - `PLAN-v2.1` 要求 `P1`（含 `k=1` 与 `k=8`）、`I1`、`I2`、`R` 共享同一个合并后的 `pi_stage1` 端点。因此 `S1` 自身使用 `b_S1 = 8` 不会在 Stage-2 内部制造分组混淆；若 `S1` 最终未达 `+5` strict 门槛，仅需重新选择更大 `b` 重跑 `S1` 即可，不污染下游。
   - **严禁事项**：不得把 `S1`（`b=8`）的吞吐、步时或显存余量外推并直接冻结为 Stage-2 的 `b_S2`；Stage-2 的 `b_S2` 仍必须在 `k=8` `MATH` 现场验证后于 `{8, 16, 32}` 中统一选定并全局冻结。
2. **禁止变参恢复与跨 `b` 混续**：
   - `S1` 从 `--steps 8` 门禁或重排恢复至 `96` 步时，必须校验并锁定不变参数（`model` 哈希、`seed=100`、`b=8`、`k=1`、`lr=1e-5`、`warmup=10`、`data=data/if_train.jsonl`、`save_steps=8`）。**任何改变 `b`、`k`、`seed` 或学习率的操作都必须从 step 0 重训，严禁从中间检查点续训。**
   - 检查点落地间隔必须从方案所述“每 10 步”改为 **`--save-steps 8`**：与 `hpc/submit.sh#L40` 及 `train.py#L611` 对齐，`8 | 96`（共 12 个对齐点）且无残波；同时验证 `checkpoint-8` 恢复与无中断运行在步数计数、`EpochRepeatSampler` 数据位置、`rewind_jsonl` 与 RNG 上一致，并严禁使用 `S1` 中间检查点评测择优（只评合并终点）。
3. **隔离 `B0 greedy` 与计时/历史样本**：
   - 将 `74989` 的 32 题独立计时记录（`544.78 s`、`37,108 MiB`）保留在 `docs/g0/`，**不得写入或混入 `cascade.b0_production` 的 `2,164` 题导出表**；继续用 `b0_production.py export` 的全覆盖断言阻断误把 greedy 或缺相结果标成 `avg@8`。

---

## 四、仍在 `P1` 启动前必须在 GPU 上实测的原条件（`S1 k=1, b=8` 无法替代）

`S1 (IF, k=1, b=8)` 仅能补测部分单卡 IF 执行指标，以下 `G0` / `launch-contract.md` 原门槛在 **`P1` 启动前仍为强制 GPU 实测项**：

1. **`k=8` 双波 `MATH` 现场实测（16 步）与 `b_S2` 冻结**：验证 `Qwen3-1.7B` 在 `8kb` 整波下的训练+生成显存峰值满足 **`<= 90%`（`<= 36,864 MiB`，预留 `>= 10%` 余量）**、`MATH` 分布下的序列长度/截断率（`IF` 不代表 `MATH` 长度与 KV 压力）、`k=1` 与 `k=8` 的组完整性/prompt 流与 `DAPO` 不变性，以及 `policy_lag 0..7` 的 IS/logprob 比率稳定性，并据此冻结 Stage-2 统一的 `b_S2 in {8, 16, 32}`。
2. **`MATH` 全量 4-sample 过滤产率与 50 条奖励人工复核**：执行 `cascade/filter_math.py`，证实筛后高质量可用样本 **`>= 3,000` 条**（且按 `PLAN-v2.1` 足以支撑 `N=144` 不重采样过载），并由研究端逐条核验 **50 条 `MATH` 实跑 `score_math` 样本**（`S1` 仅核验了 `IF` 奖励）。
3. **合并后 `S1` 的 `+5` 门禁与 `ReferenceProbe` / KL 基准构建**：运行 `cascade/merge.py --source ...` 生成唯一 `pi_stage1`，完成 merged 端点的 `IFEval +5` strict 验收，并在冻结 `pi_stage1` 上运行 Stage-2 `ReferenceProbe (beta=0.05)` 与 `256x4` Stage-1 KL bank（核实 logprob 噪声底与前向/反向 KL 估计量）。
4. **全量余额与时间总账重算**：以实测 `b_S2` 的单步时间 + `B0 (greedy + avg@8)` + `MATH` 过滤 + `P1/I1/I2/R` 预算，重新对账 `sshare` 余额（`07:04:26 UTC` 剩余 `17,158 GPU-min = 285h 58m`）及已消耗重排损耗，确认总预算可闭合。

---

## 五、未通过 / 有条件项的最小可行修正（Minimal Viable Fixes）

1. **修正 `_make_vllm` 与护栏脚本**：
   - `cascade/train.py#L143-L157`：`LLM(...)` 传参增加 `seed=int(self.args.seed)`（若存在 `None` 则报错，不隐式回退）。
   - `hpc/guard.sh` & `hpc/g0_segment.py`：仅在尚未进入 batch 时允许 `REQUEUED`/`PENDING` 重排且受 `6h / 120 GPU-min / 全局 20 GPU-h` 三重上限约束；若检测到已进 batch 后非零退出，立即终止并禁重排。
2. **把 `S1` 拆成“8 步核验闸门 -> 恢复至 96 步”并改 `--save-steps 8`**：
   - 废除方案第 4 条“每 10 步存盘”，严格沿用 `hpc/submit.sh#L40` 的 **`--save-steps 8`**。
   - **最小两段式执行**：先提交 `--steps 8 --save-steps 8` 的 `S1`（按 `74165` `b=8` 单步 `68.58 s` 估算约 `9–10` 分钟 GPU 计算），现场核对 CUDA、峰值显存（须 `<= 36,864 MiB`）、首步优化、非有限值、`k=1` 组完整性及 **50 条固定 `IF` 奖励样本+原始输出**；研究端复核通过后，再以相同参数、数据与 `checkpoint-8` 恢复续跑至 `--steps 96`（顺带在真实环境闭环验证检查点恢复、`cascade_rollout.pt`/`rewind_jsonl`/`EpochRepeatSampler` 续位与不重步计数）。
3. **显式锁定 `B0` 入口命令**：
   - 工程执行单明确写死调用 `python -m cascade.b0_production run --stage <stage> --mode greedy --work-dir <b0_work_dir>`（含 `fix_native_eos`），并显式声明使用独立状态目录、锁文件与提交目录，与 `S1` 互不阻塞、配额并发受限时串行执行。
