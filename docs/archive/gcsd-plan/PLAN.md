# Project3-GCSD research plan (living document, v2)

Owner of the plan: Researcher bot (coordinator). Executors: Codex workers (gpt-6.2-astra, xhigh). Reviewer of every sub-plan: a Google (Antigravity/Gemini) agent, checked against the goals below. The plan may be revised at any gate; every revision is logged in `docs/plan/CHANGELOG.md` with the evidence that caused it. v2 applies the 11 change requests in `docs/reviews/plan-v1-review.md`.

## 1. Goal

An end-to-end, research-grade course project (NYU DL Project 3, due 2026-12-22) whose contribution is **narrow and precise, and proven to improve a real serving product metric**.

**Working title.** Teaching the drafter the grammar: grammar-conditioned distillation of EAGLE-3 draft heads for constrained tool-call serving.

**Research question (falsifiable).** Under a JSON-schema grammar G, the target's effective next-token distribution at prefix x is the masked, renormalized distribution p_G(.|x) = p(.|x) 1[t in L_G(x)] / p(L_G(x)|x). EAGLE-3 heads are distilled from the unmasked p. Does distilling the head against p_G (the *masked teacher*) raise accepted draft tokens per verification and tool-call latency/throughput on **unseen** tool catalogs, compared with (a) the stock head, (b) a head trained identically on the same tool-call data with the raw teacher, and (c) runtime grammar masking of draft proposals where the engine supports it, with outputs identical to grammar-constrained target-only greedy decoding?

**Product claim to make or refute.** For an agent backend that serves strict tool calls, the change lowers p50/p95 latency per tool call and GPU-seconds per valid call at concurrency 1, and does not regress at 16 or on non-tool turns.

## 2. Why this topic (summary)

Training component: EAGLE-3 head (NeurIPS 2025) trained with SpecForge (ICML 2026) on a frozen open model. Real engine: SGLang EAGLE worker + XGrammar. Bottleneck evidence: vLLM issue #62130 (unmasked EAGLE-3 on constrained output, 1.44 accepted draft tokens/call, 0.97x vs AR). Closest work: SchemaFill, ToolSpec, GaaD, DistillSpec. Not certified novel against ICLR 2027; re-check at G2.

## 3. Fixed setup (change only through a logged revision)

- **Target/head pair.** Exactly one matching pair is locked in P0: `Qwen/Qwen3-4B-Instruct-2507` with `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3` (SpecForge-trained, same revision) unless P0 shows `WhiFlash/Qwen3-4B-EAGLE3` targets 2507; a head trained on a different target revision is not used for the reproduction claim.
- **Training regime.** Both trained arms initialize from the stock head, use the same parameter regime (full head fine-tune; LoRA only if memory forces it, then identical for both arms), identical data, tokens, optimizer steps, seeds and wall-clock budget. Hyperparameters and tree settings are tuned on validation only, once, and shared by both arms.
- **Teacher construction (resolves vocabulary mismatch).** EAGLE-3 uses a reduced draft vocabulary V_d. Teacher for both arms: compute target logits on the fly from stored hidden states via the frozen lm_head; raw teacher = softmax over full vocab, then restricted to V_d **without renormalization** (mass on V_d < 1, the same rule SpecForge uses); masked teacher = renormalize over L_G first, then restrict to V_d without renormalization. Log uncovered legal mass p_G(L_G \ V_d) per position. If mean uncovered legal mass on BFCL exceeds 25%, extend V_d with tool-schema tokens for **both** arms (logged revision).
- **Storage.** Store multi-layer EAGLE-3 input hidden states, final hidden state and XGrammar legal-token bitmasks per prefix; never dense 152k-vocab logits.
- **Engine.** SGLang (pinned) with XGrammar; SpecForge (pinned commit). P0/P1 determine whether draft-time masking exists in SGLang's EAGLE path. If not, arm (c) becomes "step-0 masking / forced-token filling" (whatever is supported) or a small bounded patch scoped in P2a; decided at G1.
- **Data.** Glaive function-calling v2 prompts for training generations (target-generated continuations); BFCL with whole tool families held out (frozen split file with hashes); Spec-Bench for reproduction and for the non-tool regression check.
- **Decoding.** Main table: temperature 0 (standard for strict tool calls). Temperature 0.7 only as a secondary check with a distributional and schema-validity verification.
- **Compute.** NYU HPC Burst, course account `cs_gy_6923-2026fa`, shared 300 GPU-hour allocation with Project2. A100 for training and multi-seed sweeps; L4 for P0/P1 and inference where it suffices. Remaining balance recorded in `docs/compute-ledger.md` in P0. If the balance is below ~180 L4-equivalent hours, secondary E2 cells drop to 2 seeds. Rental <= 20 USD as last resort.

## 4. Metrics

Per request; aggregated with paired bootstrap 95% CIs by tool family:
- Acceptance: accepted draft tokens per verify call and committed tokens per verify call (state the convention, alpha vs 1+alpha, everywhere); first-rejection position and cause (grammar-illegal vs legal-but-wrong).
- Token-class stratification: |L_G| = 1 (forced), |L_G| >= 2 structural syntax, |L_G| >= 2 semantic argument slots.
- Latency/throughput: TTFT, TPOT, p50/p95 end-to-end latency per tool call, output tokens/s, speedup vs constrained target-only; XGrammar cold-schema compile time separately from per-step mask time; prefix-cache hit rate; prompt/decode length distributions; host CPU utilization at concurrency 16.
- Cost: GPU-seconds per valid call; peak memory.
- Validity: 100% schema validity; output identical to **grammar-constrained** target-only greedy. On mismatch log top-1/top-2 margin; a mismatch with margin < 1e-2 is a bf16 tie (counted and reported), any other mismatch fails the run.
- Non-tool regression: Spec-Bench throughput of every trained head vs the stock head.

## 5. Phases, gates and owners

Every phase: (1) Researcher writes the sub-plan, (2) Google reviewer checks it against Sections 1-4 (`docs/reviews/<phase>-review.md`), (3) Researcher revises, (4) Codex worker executes, (5) an independent check re-runs the key number, (6) Researcher accepts at the gate.

| Phase | Output | Gate | Target date |
|---|---|---|---|
| P0 Access + environment | HPC path, pinned image, cached locked target/head pair, ledger with remaining quota; `hello` job confirms EAGLE-3 speculation stays active under `json_schema` and reports whether draft-time masking exists | hello job passes; pair locked | Dec 6 |
| P1 Prototype + benchmark harness | `bench/` (loaders, replay client, metrics above, constrained identity checker, plots); baselines: unconstrained AR, constrained AR, stock head unconstrained, stock head constrained, forced-token filling if supported | G1: reproduction of the pair's published acceptance within 10% (convention stated); deterministic acceptance spread <= 1% across repeats; wall-clock spread <= 5%; speculation verified active under `json_schema`; identity rules hold | Dec 8 |
| P2a Capture/teacher pipeline + pilot | Hidden-state + bitmask capture, on-the-fly teachers, SpecForge training hook for the masked teacher; pilot: 50k-60k-token paired update raw vs masked from the stock head; first-rejection analysis on >= 256 held-out BFCL calls | G2 (see below) | Dec 10 |
| P3 Full data + training | Full Glaive generations (300k tool tokens), heads for all arms and seeds | Pipeline tests pass; one full head per arm trained and served | Dec 12 |
| P4 Main experiments | E1: teacher {raw, masked} x arm (c) {off, on if supported}; E2: familiar vs unseen catalogs, and chat mix with tool tokens held at 300k in both arms (300k tool vs 300k tool + 300k chat, optimizer-step difference reported), including raw-teacher + chat; 3 seeds main cells | All cells with CIs; ledger updated | Dec 16 |
| P5 Product evaluation + failure analysis | Multi-turn agent replay (BFCL multi-turn) at open-loop rates of 50% and 80% of constrained-AR capacity, plus concurrency 1/16; GPU-s per valid call; failures: forced-token dominance, vocab ceiling, long free-text arguments, cold-schema compile | Claim supported, refuted or bounded with numbers | Dec 18 |
| P6 Report + repository | 8-page PDF, README with reproduction commands, saved results, figures | Clean-clone reproduction of one main number | Dec 21 |

**G2 (Dec 10).** Evaluate overall and on |L_G| >= 2 positions. STOP the masked-teacher claim if fewer than 10% of first rejections are grammar-illegal **and** the masked teacher gains < 0.15 accepted draft tokens per verify call over the raw teacher on both views, or if uncovered legal mass > 25% cannot be fixed by the V_d extension. Pivot stays inside this codebase: (i) a systems study of runtime draft masking vs distillation, or (ii) draft-vocabulary adaptation for tool schemas. Re-run the novelty check at G2.

## 6. Course rubric mapping

Baseline: stock-head reproduction (P1). Extension: grammar-conditioned distillation (P2a-P4). Controlled experiments: E1 and E2. Seeds: 3 on main cells. Visualizations: acceptance by token class, latency CDFs, speedup vs concurrency, uncovered-mass histogram. Failure analysis: P5. Fairness: Section 3 training regime.

## 7. Risks and responses

- Duo for HPC: one reusable session; owner approves on request.
- Forced tokens dominate the mean: stratified reporting (Section 4) and the forced-token filling control.
- V_d excludes legal tokens: logged uncovered mass; extension rule in Section 3.
- No draft-time masking in SGLang: arm (c) replaced as in Section 3; decided at G1.
- Speedup disappears at concurrency 16: reported as a finding.
- Novelty collision later: narrow the claim to the measured product effect and cite the collision.
- Quota exhaustion: ledger checks at every gate; seeds reduced on secondary cells first.
