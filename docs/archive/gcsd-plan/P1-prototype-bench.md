# P1 sub-plan: prototype and benchmark harness (deliverable skeleton)

Read `docs/plan/PLAN.md` and `docs/env.md` first. Starts after the P0 gate passes.

## Goal
A benchmark harness that every later experiment uses unchanged, plus the baseline table. Before any training, we must be able to measure the product metric precisely and reproducibly.

## Deliverables
1. `bench/` package:
   - Workload loaders: Spec-Bench (reproduction), BFCL (held-out tool families, frozen split file with hashes), Glaive (training-side validation only).
   - Request replay client over SGLang's HTTP API: closed-loop concurrency 1/4/16 and an open-loop arrival trace from a fixed seed; JSON-schema constraint per request when the workload has one.
   - Metrics: accepted draft tokens per verify call, total committed tokens per verify call, first-rejection position and whether the rejected draft token was grammar-illegal at that prefix (needs the legal set: query XGrammar's matcher offline on the logged draft), output tokens/s, TTFT, TPOT, p50/p95 latency, GPU-seconds per valid call, peak memory, draft vs verify time if SGLang exposes it (otherwise state the proxy used).
   - Identity checker: every speculative output must equal target-only greedy output for the same request; any mismatch fails the run.
   - Results as JSONL per request plus a summary JSON; plotting script for latency CDF, acceptance histogram, speedup vs concurrency.
2. Baseline table (`results/p1/baseline.md`) on one GPU type, 3 repeated runs each: target-only autoregressive; stock EAGLE-3 head; stock head with JSON-schema constraint; for BFCL, constrained target-only too.
3. Reproduction: Spec-Bench acceptance length of the stock head vs the model card's 4.73 (state the card's settings: 8 draft steps, top-k 10, 60 tree tokens; and ours). Investigate any gap > 10% before moving on.
4. Unit tests for metric computation and the identity checker (run on CPU with recorded fixtures).

## v2 changes (from docs/reviews/plan-v1-review.md)
- Identity: constrained speculative runs must match **grammar-constrained** target-only greedy output; unconstrained runs match unconstrained target-only. Require 100% schema validity on constrained runs. On any mismatch log the target top-1/top-2 logit margin; margin < 1e-2 counts as a bf16 tie (reported), anything else fails.
- Baselines add: unconstrained AR (validity reference) and forced-token filling if SGLang supports it.
- Metrics add: token-class stratification (|L_G| = 1; >= 2 structural; >= 2 argument slots); XGrammar cold-schema compile time separately from per-step mask time; prefix-cache hit rate; prompt/decode length distributions; host CPU utilization at concurrency 16; state the acceptance convention (accepted draft tokens vs committed tokens per verify call) in every table.
- Target date: Dec 8.

## Gate G1
- Reproduction within 10% of the locked head's published acceptance, with the convention stated, or a documented, accepted explanation.
- Deterministic acceptance spread across repeats <= 1%; wall-clock tokens/s spread <= 5% (shared HPC).
- Speculation verified active under `json_schema`.
- Identity rules above hold.
- Compute used recorded in the ledger.

## Out of scope
Any training; any change to SGLang internals beyond logging hooks needed for metrics (keep hooks as a small, documented patch).
