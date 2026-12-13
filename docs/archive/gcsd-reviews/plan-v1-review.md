# Independent Review: Project3-GCSD Research Plan (v1)

**Reviewer:** Google (Antigravity / Gemini) reviewer  
**Date:** 2026-12-04  
**Documents reviewed:**
- `docs/plan/PLAN.md`
- `docs/plan/P0-access-env.md`
- `docs/plan/P1-prototype-bench.md`
- Background context: `specdec-lineage.md`

---

## 1. Verdict per Document

| Document | Verdict | Summary Reason |
|---|---|---|
| `docs/plan/PLAN.md` | **REVISE** | Strong, narrow core hypothesis and good course-rubric alignment, but contains a P2/P3 dependency inversion (P2 requires P3's capture and training pipeline), unresolved confounds (draft-vocab coverage vs. renormalization, unspecified head initialization/adapter regime, E2 tool-token dilution), a hidden SGLang engineering risk for draft-time masking, an over-optimistic Dec 5–7 schedule, an L4 compute budget likely to exceed the remaining shared 300 GPU-h allocation, and an unviable Dec 7 fallback pivot. |
| `docs/plan/P0-access-env.md` | **APPROVE WITH CHANGES** | Clean plumbing scope, good Duo/secrets/scratch discipline, and version pinning. Needs an explicit check in `hello.sbatch` that SGLang keeps EAGLE-3 speculation active under XGrammar `json_schema` (and whether draft-time masking exists out of the box), an initial remaining-quota entry from Project2 in `docs/compute-ledger.md`, and a realistic 2-day window. |
| `docs/plan/P1-prototype-bench.md` | **APPROVE WITH CHANGES** | Solid benchmark skeleton, but G1 needs fixes: clarify *constrained* target-only identity and bf16 tie-break handling, separate deterministic acceptance-length checks from shared-HPC wall-clock jitter (3% is too tight), resolve the `alpha` vs `1 + alpha` convention and head-revision fallback if `WhiFlash` targets non-2507 `Qwen3-4B`, and log XGrammar schema compilation time alongside per-token masking CPU time. |

---

## 2. Scientific Validity

### 2.1 Falsifiability
The central question—holding training trajectories fixed and changing only the teacher distribution at each prefix from unmasked $p_{\text{target}}(\cdot \mid x_{<t})$ to grammar-masked, renormalized $p_{\text{target}}(\cdot \mid x_{<t}, G)$—is **in principle falsifiable and cleanly isolates a single training-objective change**. The `(raw vs. masked teacher) x (draft-time masking off vs. on)` factorial in E1 is well-motivated.

However, several unaddressed confounds and engineering gaps currently prevent a fair test:

### 2.2 Confound Audit
1. **Head initialization, target revision, and training parameterization (major):**
   - `PLAN.md` lists two candidate baseline heads (`WhiFlash/Qwen3-4B-EAGLE3` and `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3`), while `PLAN.md` omits how P3/P4 initializes and updates the student (`WhiFlash` vs. `taobao-mnn` vs. random init; LoRA rank-16 mentioned in `specdec-lineage.md` vs. full-head fine-tuning).
   - If `WhiFlash/Qwen3-4B-EAGLE3` was trained against the earlier `Qwen/Qwen3-4B` release rather than `Qwen/Qwen3-4B-Instruct-2507`, using it on `2507` introduces a target-revision mismatch in both P1 reproduction and P3 initialization.
   - Fairness also requires tuning optimization hyperparameters (learning rate, warmup/decay, KL loss temperature/weights) on validation *equally* across raw-teacher and masked-teacher arms rather than freezing hyperparameters tuned for one arm.

2. **Draft vocabulary (`d2t` pruning) vs. "masses sum to 1 on legal sets" (mathematical contradiction):**
   - Qwen3 uses a large vocabulary (~152k tokens), whereas EAGLE-3 heads typically operate over a pruned draft vocabulary (often ~32k frequent tokens).
   - `PLAN.md` P3 requires *"two teachers mapped to the draft vocabulary, uncovered-mass log"* and *"teacher masses sum to 1 on legal sets"*, while Section 7 notes *"Draft vocabulary excludes legal tokens: log uncovered mass; this is a ceiling, not a bug."*
   - Both cannot hold simultaneously when some legal tokens fall outside the draft vocabulary:
     - If you map the masked teacher to `draft_vocab` **without** renormalizing over `legal ∩ draft_vocab`, the teacher target over `draft_vocab` sums to $1 - \text{uncovered\_mass} < 1$.
     - If you **renormalize** over `legal ∩ draft_vocab`, the student is distilled toward a distorted conditional distribution that omits legal tail tokens (such as schema-specific field names or rare argument tokens).
   - Moreover, if the stock head's draft vocabulary was built from general chat/web text rather than JSON/tool calls, many schema keys/punctuation tokens may be missing entirely, creating an artificial ceiling for both raw and masked heads. You must decide and document one consistent rule (e.g., measure uncovered legal mass on Glaive/BFCL in P2 first; if high, compare keeping stock `d2t` vs. extending/rebuilding `d2t` before P3).

3. **Data volume and E2's 0% / 50% plain-chat confound:**
   - `specdec-lineage.md` notes holding total token counts constant in E2 (`0%/50% plain chat`). If total tokens are fixed (e.g., 300k), the 50% chat arm receives **half as many tool-call tokens (150k vs. 300k)**. Any degradation on tool calls then confounds **forgetting/capacity dilution from chat** with **50% fewer tool-call training tokens**.
   - Also, E2 crosses `familiar vs. unseen catalogs x 0%/50% chat mix`, yet `PLAN.md` does not explicitly specify whether the `raw-teacher` control is also run at 50% chat mix or only `masked-teacher` is tested.

4. **Draft-time grammar masking implementation scope & tree settings:**
   - `P1` declares *"any change to SGLang internals beyond logging hooks"* out of scope, yet `E1` requires `draft-time masking (off / on)`.
   - In speculative decoding with multi-step trees (e.g., 8 draft steps, 60 tree tokens), runtime draft-time masking requires advancing/rolling back XGrammar matcher states across draft tree branches in `eagle_worker_v2.py` (which is non-trivial and is precisely the synchronous bottleneck cited from GaaD). `PLAN.md` does not verify whether the pinned SGLang release already supports a toggle for draft-time tree masking or whether SGLang currently either (a) verifies grammar only at the target step, or (b) silently disables EAGLE-3 when a `json_schema` is passed.
   - Tree settings (`steps`, `topk`, `num_draft_tokens`) must be tuned only on validation—and separately checked at concurrency 1 vs. 16, because optimal tree size shrinks rapidly with batch size.

5. **Forced tokens and multi-step EAGLE-3 training:**
   - At forced positions ($|L_G| = 1$), the grammar-masked teacher is a one-hot point mass. Under cross-entropy/forward KL, forced positions can dominate gradients or push logits aggressively, while at runtime **forced-token filling** (deterministically inserting single-choice grammar tokens without neural drafting) captures those exact tokens at zero training cost. `specdec-lineage.md` flagged including a `forced-token filling` control, which was dropped from `PLAN.md`.
   - Grouping all $|L_G| \ge 2$ positions together still conflates shallow JSON structural choices (e.g., quote/whitespace/field-name disambiguation) with semantic argument choices (tool name, enum, argument values).

6. **Logit capture storage and I/O feasibility in P3:**
   - `specdec-lineage.md` states *"capture XGrammar's legal set at each prefix and target logits before masking"*. Saving dense target logits for 300k tokens over a ~152k vocabulary in bf16/fp16 requires **~91 GB** (and ~182 GB if adding 300k chat tokens), creating severe HPC scratch and disk-I/O bottlenecks during multi-epoch training.
   - SpecForge normally avoids this by capturing **hidden states** (~1.5 GB for last-layer bf16 hidden states over 300k tokens) and running the frozen `lm_head` projection (~0.8 GB) on the fly during training to obtain exact target logits before masking. `PLAN.md` should mandate `lm_head`-from-hidden-state (or sparse legal-set + top-$k$ logit capture), never dense 152k-vocab dumps.

### 2.3 Lossless Identity Check Correctness
The lossless check as written (`output identical to target-only greedy on every request`; `any mismatch fails the run`) has three technical gaps:
1. **Constrained vs. unconstrained reference:** `P1` line 13 says *"target-only greedy output"* without explicitly saying **grammar-constrained** target-only greedy output. Speculative decoding with an active target grammar verifier preserves the *constrained* target distribution, not the unconstrained one.
2. **Floating-point tie-breaks in tree verification:** Batched tree verification (FlashInfer/Triton tree attention over `1 + 60` tokens, or batched at concurrency 4/16) is not bit-identical to batch-1 autoregressive target decoding in bf16/fp16. Near-tied logits ($\Delta z \lesssim 10^{-2}$) can legitimately flip greedy `argmax` without any algorithmic bug. Treating *any* single mismatch as a hard failure without inspecting the target logit margin at the divergent position will create false failures.
3. **Greedy identity does not verify $T > 0$ losslessness:** `PLAN.md` mentions *"also temperature 0.7 for the main table if time allows."* Passing `temp = 0` identity proves deterministic greedy equivalence and stop/mask alignment, **not** that speculative residual sampling at $T = 0.7$ correctly combines masked $p_{\text{target}}(\cdot \mid G)$ with unmasked or masked $q_{\text{draft}}$. At $T > 0$, any illegal probability mass in $q_{\text{draft}}$ caps acceptance probability, and subtle residual-sampling bugs can alter the output distribution or leak invalid syntax even when greedy passes 100%.

### 2.4 What a Skeptical Reviewer Would Attack First
1. **"Why not just apply runtime draft masking (or forced-token filling)?"** If runtime draft masking eliminates 100% of illegal proposals on *any* unseen schema with zero training, the paper must show *mechanistically* why offline grammar-conditioned distillation wins—either because runtime tree-masking CPU synchronization kills latency, or because redistributing mass across legal branches before top-$k$ tree pruning raises acceptance even *with* draft masking on.
2. **"You just memorized JSON syntax from Glaive."** Without separating forced tokens, JSON punctuation/key tokens, and semantic argument/tool-selection tokens—and without showing `masked-teacher` beats `raw-teacher` (not just `stock`)—gains look like generic domain fine-tuning.
3. **"Your `Qwen3-4B` stock head wasn't matched or wasn't trained for tool calling."** If `WhiFlash` doesn't match `Instruct-2507` or wasn't trained on function calling, beating stock is trivial; the decisive comparison is strictly `masked-teacher` vs. `raw-teacher` and vs. `draft-time masking` / `forced-token filling`.
4. **"What happens to plain chat / general turns?"** Distilling on 100% grammar-masked tool calls may degrade non-tool speculative acceptance, hurting real agents that alternate between reasoning/text and tool calls.

---

## 3. Product Claim

> *"For an agent backend that serves strict tool calls, the change lowers p50/p95 latency per tool call and GPU-seconds per valid call at concurrency 1 and does not regress at 16, with identical outputs."*

### 3.1 Do the Current Metrics Demonstrate It?
Partially, at the decode level (`p50/p95 end-to-end latency per tool call`, `GPU-seconds per valid call`, `TTFT`, `TPOT`, `draft/verify split`, `grammar-mask CPU time`), **provided** the workload reflects actual agent serving. Currently, several pieces needed to substantiate a real product improvement are missing:

### 3.2 What Is Missing
1. **Cold vs. warm schema compilation time (critical for *unseen* tool catalogs):**
   - On an *unseen* tool catalog, XGrammar must compile the JSON schema into a grammar FSM/matcher before the first token is verified. If schema compilation takes tens to hundreds of milliseconds on CPU, it hits TTFT directly on unseen schemas and can dominate a short tool call's p95 latency. P1/P5 must log XGrammar **compile time** separately from **per-step bitmask time** (both cold-schema and cached-schema).
2. **Open-loop arrival rates calibrated to server capacity:**
   - `PLAN.md` frames the product claim at concurrency 1 and 16 (closed-loop), while `P1`/`P5` mention open-loop arrivals without specifying arrival rates $\lambda$. Closed-loop tests hide queueing delay (where faster per-request service time produces the largest p95 latency drops in production). Test open-loop arrivals at fixed fractions (e.g., 50% and 80%) of constrained-AR saturation throughput.
3. **Prefill/TTFT dominance & RadixAttention prefix caching:**
   - Tool-call prompts carry long tool definitions (often 1k–3k+ tokens) while tool-call outputs are short (often 25–80 tokens). If prefill takes 150–300 ms and decode takes 200 ms, even a 1.5x decode speedup only yields ~20–25% end-to-end call latency gain; with SGLang RadixAttention prefix caching on multi-turn BFCL, prefill shrinks and decode gains matter much more. Report **prefix-cache hit rate** and **prompt/output token length distributions** alongside decode-only vs. end-to-end speedup.
4. **Unconstrained target-only reference & non-tool regression test:**
   - Because constrained greedy outputs are identical across arms, `GPU-seconds per valid call` scales trivially with latency across constrained arms. Reporting **unconstrained AR** as a reference row in P1/P5 establishes the validity gain that justifies using XGrammar in the first place.
   - Evaluating the masked-trained heads on **plain-chat / Spec-Bench** (and mixed text + tool turns) at inference verifies that improving strict tool calls does not regress general agent turns.
5. **CPU saturation & goodput under SLO:**
   - At concurrency 16, XGrammar bitmask checks (especially if draft-time masking is on) can saturate host CPU cores. Record **CPU utilization** and **sustainable goodput (valid tool calls/sec)** under a concrete latency SLO (e.g., p95 < 1.0 s or 2.0 s).

---

## 4. Feasibility: Schedule, Compute Budget, and Model/GPU Choice

### 4.1 Schedule Realism (Deadline: 2026-12-22; 18 Days Remaining)
The current milestones for **P0 (Dec 5)**, **P1 (Dec 6)**, and **P2 (Dec 7)** are **unrealistic**:
- **P0 in 1 day:** Setting up Burst via SSH + Duo 2FA (waiting on human approvals), building a compatible Apptainer/Singularity image with pinned SGLang + XGrammar + SpecForge + PyTorch/FlashInfer, downloading weights, and debugging Slurm queues typically takes 1.5–3 days.
- **P1 in 1 day:** Building `bench/`, dataset loaders (Spec-Bench, BFCL held-out splits, Glaive), SGLang instrumentation hooks, offline XGrammar prefix legal-set extraction, unit tests, and 3-repeat baseline sweeps—plus investigating any >10% acceptance gap—is 2–3 days of engineering and GPU time.
- **P2/P3 dependency inversion:** P2 (due Dec 7) requires running a *"30k-token paired update raw-teacher vs masked-teacher"* and first-rejection analysis, **before P3 (due Dec 10) builds the data capture and training pipeline**. In practice, P2 forces ~80% of P3's pipeline to exist by Dec 7, guaranteeing a slip.
- **Unviable Dec 7 fallback:** Switching to *suffix-fallback training* (ArcticInference + SGLang hybrid KV-cache engineering + SWE-smith/BIRD regeneration, plus a known Dec 1 collision `SpecRouter/ReFit`) with <12–14 days left is far too high-risk for a fixed Dec 22 deadline. Any G2 pivot must stay inside the existing SGLang + SpecForge + BFCL/Glaive codebase.

### 4.2 Compute Budget Estimate (Shared 300 GPU-hour Allocation with Project2)
Because `PLAN.md` does not record how much of the 300 GPU-h allocation Project2 has already spent (or whether NYU HPC bills L4 and A100 identically per GPU-hour), we estimate both **L4** and **A100** separately (A100 is roughly 3–4x faster than L4 on memory-bound 4B decoding and ~2.5–3x faster on training).

| Phase | Scope / Workload | Est. L4 GPU-h | Est. A100 GPU-h | Notes / Overrun Risks |
|---|---|---|---|---|
| **P0** Env & hello | Container test, `hello.sbatch`, SGLang+XGrammar check | 2–6 | 1–3 | Low unless container rebuilds need GPU nodes. |
| **P1** Prototype & baselines | Hooks debug, Spec-Bench (480 prompts x 3 runs x 2), BFCL/constrained AR x 3 runs x concurrency sweep | 12–25 | 4–9 | L4 c=1 AR at ~35–55 tok/s makes Spec-Bench 3x repeats slow; keep P1 BFCL subset bounded (e.g., 250–400 calls). |
| **P2** Pilot (kill test) | 30k capture + 2 paired trainings + >=128 BFCL eval + rejection analysis | 5–10 | 2–4 | Requires P3 capture+loss prototype ready. |
| **P3** Data + 1 full head | 300k Glaive (+150k–300k chat if needed) capture + 1 full head training + unit/e2e test | 12–22 | 5–9 | **Overrun risk** if dense 152k logits are saved to disk instead of using `lm_head` on captured hidden states. |
| **P4** Main experiments | 8–11 remaining heads (E1 raw/masked x 3 seeds + E2 50% chat x 3 seeds) + eval sweep (c=1/4/16 + open-loop, familiar/unseen, chat) | 85–165 | 32–62 | **Major overrun risk on L4:** 9–12 heads at 7–14 L4-h/head + 30–50 L4-h eval easily hits 100–165 L4-h alone. |
| **P5** Product eval & failures | BFCL multi-turn open-loop replay + failure analyses | 10–20 | 4–8 | Multi-turn prompts increase prefill time. |
| **P6** Clean reproduction | Independent clean-clone re-run of 1 key number | 3–6 | 1–2 | Keep verification scoped to 1 seed/arm. |
| **Total** | **Full end-to-end project** | **129–254 L4-h** | **49–97 A100-h** | **If Project2 used >50–100 GPU-h, an all-L4 12-head plan will exhaust the 300 GPU-h cap.** |

**Budget verdict:** Running full P3–P4 training exclusively on L4 with 9–12 heads risks exhausting the shared 300 GPU-h budget (and the $20 rental fallback only buys ~15–25 L4-h or ~10–15 A100-h). Prioritize **A100 for P3–P4 training** (if queue times allow and NYU bills 1 GPU-h equally per device-hour), keep L4 for P0/P1/inference sweeps, and verify the exact remaining Project2+Project3 balance in P0.

### 4.3 Target Choice: `Qwen3-4B-Instruct-2507` on L4
- **VRAM fit (24 GB L4):** Good. Target weights (~8 GB bf16) + EAGLE-3 head (~0.5–0.8 GB) + CUDA/FlashInfer workspace (~2–3 GB) leave ~12–13 GB for KV cache—enough for concurrency 16 at 2k–4k context. Training the draft head from captured hidden states + `lm_head` (~0.8 GB) easily fits in 24 GB.
- **Arithmetic intensity / speedup realism:** On L4 (~300 GB/s, ~121 TFLOPS FP16, ridge point ~200 tokens), `c=1` with 60 draft tree tokens remains memory-bandwidth-bound (strong potential for speculative speedup), while `c=16` crosses the ridge point into compute-bound verification (where speedup naturally diminishes). This makes `4B on L4` an instructive, realistic testbed for the `c=1` vs. `c=16` product claim.
- **Smaller vs. larger alternatives:**
  - *Smaller (0.6B–1.7B):* Faster runs, but poor BFCL tool-calling competence and weak draft-to-target compute ratio; also lacks the `WhiFlash`/`taobao-mnn` 4B EAGLE-3 checkpoints.
  - *Larger (8B–14B):* 14B bf16 (~28 GB) does not fit on a 24 GB L4; 8B (~16 GB) squeezes KV cache at concurrency 16 and doubles training/capture GPU-hours.
- **Conclusion:** Keep **4B on L4** for inference and P0/P1, **provided** P0 confirms a clean head/target revision match (`Qwen3-4B-Instruct-2507` vs. `Qwen3-4B`) and P1 confirms constrained BFCL accuracy is high enough for meaningful evaluation. Use **A100** where available for P3/P4 bulk training.

---

## 5. Gate Thresholds (G1 and P2 / G2)

### 5.1 Gate G1 (End of P1)
- **Issue 1 (10% Spec-Bench gap & convention):** `WhiFlash/Qwen3-4B-EAGLE3` reports 4.73 on an H100; papers/engines inconsistently report *accepted draft tokens* ($\alpha$) vs. *total committed tokens* ($1 + \alpha$). Additionally, if `WhiFlash` was trained on non-2507 `Qwen3-4B`, `taobao-mnn` becomes the baseline and does not share the 4.73 target.
  - *Fix:* Define the exact metric convention ($\alpha$ vs. $1+\alpha$), confirm head/target revision match first, and calibrate G1 against the matching head's documented reference (keeping the 10% investigation trigger).
- **Issue 2 (3% throughput spread too tight on shared HPC):** Shared HPC nodes exhibit CPU/PCIe/thermal jitter that can exceed 3% on HTTP wall-clock `tok/s` at `c=1`.
  - *Fix:* Require deterministic **mean acceptance length spread <= 1.0%** across repeats (at `temp=0`), and relax wall-clock **decode tok/s spread to <= 5%** on the same GPU type (pinned node/clock where possible).
- **Issue 3 (Identity strictness & missing XGrammar checks):** Bf16 tree-attention tie-breaks can cause rare legitimate `argmax` flips, while G1 currently fails to verify that SGLang actually runs EAGLE-3 speculation when `json_schema` is active.
  - *Fix:* Require **100% schema validity** on constrained BFCL, **active speculative verify calls > 0** (confirming XGrammar does not silently fall back to AR), and **0 unexplainable greedy mismatches** (any mismatch must be logged with target top-1 vs. top-2 logit margin; fail only if margin $\ge 10^{-2}$ or syntax diverges).

### 5.2 Gate G2 (End of P2)
- **Issue 1 (Statistical noise on 30k tokens / 128 calls):** With `>= 128` BFCL calls, the standard error of mean accepted tokens is roughly $\sim 0.10$–$0.12$. A hard kill at `< 0.15` delta after only a 30k-token update risks killing a real signal due to under-training or sample variance.
  - *Fix:* Increase the pilot eval set to **>= 256 held-out calls** (still fast to infer, ~2x better SE) and pilot **50k–60k tokens** (3–5 epochs, matching P3's LR schedule). Set the kill threshold with a paired bootstrap check: stop if **masked-teacher fails to beat raw-teacher by >= 0.10 accepted draft tokens/call (or >= 0.15 at multi-choice $|L_G| \ge 2$ positions)** OR if the 95% paired CI includes $\le 0$ on multi-choice positions.
- **Issue 2 (`< 10%` grammar-invalid first rejections omits forced-token distinction & draft masking check):**
  - *Fix:* Measure grammar-invalid first rejections on the **stock head** at **both overall and $|L_G| \ge 2$ positions**. Stop if `< 10%` of first rejections are grammar-invalid overall **or** if `(raw-teacher + runtime draft masking)` beats `(masked-teacher, unmasked)` in end-to-end `tok/s` at `c=1` AND the gap is within noise (which would mean runtime masking already solves the problem cheaper than training). Also check **uncovered draft-vocab mass**: if `> 25%` of legal probability mass at $|L_G| \ge 2$ positions falls outside `draft_vocab`, require rebuilding/extending `draft_vocab` before P3 rather than proceeding blindly.
- **Issue 3 (Unrealistic Dec 7 fallback pivot):**
  - *Fix:* Remove the Dec 7 pivot to *suffix-fallback training*. If G2 kills the masked-teacher hypothesis, pivot inside the existing codebase to either (a) **schema/tool-aware draft-vocab + KL adaptation** (if uncovered-vocab mass caused the failure), or (b) **runtime draft-tree grammar masking + forced-token filling vs. raw-teacher systems study** (if runtime masking outperformed masked training), preserving all P0–P2 infrastructure for the Dec 22 deadline.

---

## 6. Concrete, Numbered Change Requests (Most Important First)

1. **Fix the P2/P3 pipeline dependency and rebalance the Dec 5–10 schedule (`PLAN.md` §5).**  
   Move the capture + masked-KL training implementation explicitly into a combined **P2a (Pipeline + Pilot)** or push P2's gate to **Dec 9–10** (e.g., P0: Dec 4–6, P1: Dec 6–8, P2 pilot + capture pipeline: Dec 8–10, P3 full data/train: Dec 11–12, P4 experiments: Dec 12–16, P5: Dec 17–18, P6: Dec 19–21). *Why:* P2 cannot run a 30k-token paired update by Dec 7 before P3 builds the capture and training code by Dec 10.

2. **Resolve the `draft_vocab` uncovered-mass vs. normalization contradiction (`PLAN.md` §3, §5 P3, §7).**  
   Specify in P3 exactly how teacher probabilities over `L_G` are projected onto `draft_vocab`: either (a) train against the full/extended `lm_head` or a tool-augmented `draft_vocab` if uncovered legal mass on BFCL/Glaive exceeds a threshold (e.g., 15–25%), OR (b) explicitly specify whether renormalization happens over `L_G` *before* clipping to `draft_vocab` (mass $< 1$ on `draft_vocab`) vs. over `L_G ∩ draft_vocab` (sums to 1, but drops tail legal tokens), and verify both teachers use the exact same masking/skipping rule. *Why:* Currently P3 asserts teacher masses sum to 1 on legal sets while Section 7 acknowledges excluded legal tokens.

3. **Mandate hidden-state + on-the-fly `lm_head` capture instead of dense 152k-vocab logit storage (`PLAN.md` §5 P3).**  
   Explicitly specify storing multi-layer EAGLE-3 hidden states, the final target hidden state, and XGrammar legal-token bitmasks/IDs per prefix, computing raw and masked teacher logits on the fly via the frozen `lm_head` during SpecForge training. *Why:* Dumping dense fp16 logits for 300k–600k tokens over a ~152k vocabulary requires ~90–180 GB and will bottleneck L4 training I/O and scratch quotas.

4. **Audit SGLang EAGLE-3 + XGrammar draft-time masking in P0/P1 before locking E1 (`P0-access-env.md`, `P1-prototype-bench.md`, `PLAN.md` §5 P4).**  
   Verify in P0 (`hello.sbatch`) that passing `json_schema` keeps EAGLE-3 speculation active and inspect `eagle_worker_v2.py` + `xgrammar_backend.py` to determine whether draft-time tree masking already exists. If it does not exist, either scope a small, bounded implementation patch into P1/P2 or replace the `draft-time masking ON` arm with an existing supported baseline (e.g., step-0 masking or constrained AR + forced-token filling). *Why:* `P1` forbids SGLang internal changes beyond logging hooks, yet `E1` requires toggling draft-time masking on/off.

5. **Specify baseline head/target revision matching, initialization, and adapter parity (`PLAN.md` §3, §6; `P0-access-env.md` #4).**  
   In P0, confirm whether `WhiFlash/Qwen3-4B-EAGLE3` matches `Qwen/Qwen3-4B-Instruct-2507` or the older `Qwen/Qwen3-4B`; lock a single matching target+head pair before P1. In `PLAN.md` §3/§6, explicitly document initialization (from the stock head vs. scratch), parameter regime (e.g., full head vs. rank-16 LoRA merged before serving), and equal validation-only hyperparameter tuning for both raw-teacher and masked-teacher. *Why:* Eliminates target-revision and training-capacity confounds.

6. **Fix the lossless identity checker in `P1-prototype-bench.md` (#1.4, G1) and handle $T = 0.7$ safely (`PLAN.md` §3).**  
   Specify that constrained speculative runs must match **grammar-constrained** target-only greedy output (not unconstrained), require 100% JSON schema validity, and log target top-1/top-2 logit margins on any mismatch (failing only on syntax errors or non-tie divergence $\Delta z \ge 10^{-2}$). Either make `temp = 0` the sole main-table setting (standard for strict tool calls) or add a KL/distribution and schema-validity verification before reporting `temp = 0.7`. *Why:* Prevents false G1/P4 failures from bf16 tree-attention ties and prevents false confidence about stochastic losslessness at $T = 0.7$.

7. **Add `forced-token filling` (and unconstrained AR reference) plus finer token-class stratification (`PLAN.md` §4, §5 P4; `P1-prototype-bench.md` #2).**  
   Include an unconstrained AR row in P1/P5 to quantify baseline validity, add a `forced-token filling` control (or isolate $|L_G|=1$ vs. $|L_G| \ge 2$ structural syntax vs. $|L_G| \ge 2$ semantic/argument slots) in E1/P5, and measure inference throughput on **plain chat / Spec-Bench** for the masked-trained heads. *Why:* Answers a reviewer's top objection—whether gains exceed deterministic syntax filling and whether tool specialization breaks non-tool agent turns.

8. **Remove the plain-chat token-count confound in E2 (`PLAN.md` §5 P4).**  
   In E2's `0% vs. 50% plain chat` comparison, either match **tool-call training tokens** across arms (e.g., 300k tool vs. 300k tool + 300k chat, explicitly noting 2x optimizer steps) or keep total tokens fixed at 300k and include the `raw-teacher + 50% chat` arm as well as explicitly acknowledging the 50% tool-token reduction. *Why:* Prevents attributing reduced tool-call exposure to chat-induced interference.

9. **Measure XGrammar cold-schema compilation time, prefix length / cache hit rate, and open-loop saturation in the product harness (`P1-prototype-bench.md` #1.2, `PLAN.md` §4, §5 P5).**  
   Log cold vs. cached XGrammar schema compilation latency separately from per-step masking CPU time, report RadixAttention prefix-cache hit rates and prompt/decode length distributions, record host CPU utilization at concurrency 16, and test open-loop arrival rates at calibrated fractions (e.g., 50% and 80%) of constrained-AR capacity. *Why:* Cold schema compile time and prefill TTFT can dominate short unseen tool calls and decide whether decode speedups yield real product latency improvements.

10. **Refine Gate G1 and Gate G2 criteria and replace the Dec 7 fallback topic (`P1-prototype-bench.md`, `PLAN.md` §5 P2).**  
    In G1: disambiguate $\alpha$ vs. $1+\alpha$, split deterministic acceptance spread ($\le 1\%$) from shared-HPC wall-clock spread ($\le 5\%$), and assert active speculative verification under `json_schema`. In G2: evaluate on $\ge 256$ held-out BFCL calls after a 50k–60k token paired run, test both overall and $|L_G| \ge 2$ rejection/gain criteria, check `uncovered_mass <= 25%`, and replace the risky ArcticInference suffix-fallback pivot with an in-codebase pivot (draft-vocab adaptation or systems study of runtime draft masking vs. distillation). *Why:* Avoids noisy 30k-token/128-call false kills and ensures any G2 pivot finishes before Dec 22.

11. **Track remaining shared 300 GPU-h quota in P0 and prioritize A100 for P3/P4 training (`P0-access-env.md` #6, `PLAN.md` §3, §5).**  
    Record Project2's consumed GPU-hours and the exact remaining balance in `docs/compute-ledger.md` during P0, verify whether NYU HPC bills L4 and A100 identically per GPU-hour, and allocate A100s to P3/P4 multi-seed training (reserving L4 for P0/P1/inference) or reduce P4 seeds from 3 to 2 on secondary E2 cells if remaining balance is below ~180 L4-equivalent hours. *Why:* A full 9–12 head P4 sweep on L4 (~129–254 L4-h total) risks exhausting the shared 300 GPU-h allocation.
