# P0 sub-plan: HPC access and pinned environment

Read `docs/plan/PLAN.md` first. This phase has no research design choices; it builds the plumbing every later phase uses.

## Deliverables
1. `docs/env.md`: the exact, working access path from this Windows machine to an NYU GPU (which cluster: Burst via `ssh burst` from Greene/Torch, or Torch directly; which Slurm account and partitions; how Duo is handled), with versions.
2. `scripts/hpc/`: small scripts to sync the repo to scratch, submit a job, tail logs, and fetch results. No personal NetID or secrets in the repo; read them from environment variables or `~/.ssh/config`.
3. A pinned Singularity/Apptainer overlay or container recipe with: SGLang (a release that supports EAGLE-3 speculative decoding and XGrammar JSON-schema constraints for Qwen3), XGrammar, SpecForge (pinned commit), PyTorch matching SGLang. Record every version and the reason it was chosen in `docs/env.md`.
4. Cached on HPC scratch: `Qwen/Qwen3-4B-Instruct-2507` (pinned revision) and the candidate EAGLE-3 heads `WhiFlash/Qwen3-4B-EAGLE3` and `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3`. Record which target revision each head was trained against (from model cards/configs).
5. `jobs/hello.sbatch` result: an SGLang server on one L4 (or A100 if L4 is unavailable) with the EAGLE-3 head returns (a) one greedy completion, (b) one completion constrained by a JSON schema, and logs SGLang's speculative-decoding acceptance statistics. Save the log under `results/p0/`.
6. `docs/compute-ledger.md`: first entry is the account's consumed and remaining GPU-hours (Project2 shares the 300 GPU-hour allocation; query Slurm accounting), and whether L4 and A100 are billed the same per GPU-hour. Then GPU-minutes per job and a running total.
7. (v2, from review) Lock exactly one target/head pair: confirm from configs/cards which target revision each candidate head was trained on; prefer `Qwen3-4B-Instruct-2507` + `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3` unless `WhiFlash` also targets 2507. Record the published acceptance numbers and settings for the locked head.
8. (v2) In `hello`, prove EAGLE-3 speculation stays active when a `json_schema` constraint is passed (acceptance stats non-trivial, verify calls < tokens). Read SGLang's EAGLE worker and XGrammar backend and write in `docs/env.md` whether draft tokens are masked by the grammar at draft time, at verify time only, or not at all, with file/line references.

Target date for P0: Dec 6.

## Rules
- Duo: before any action that triggers a Duo push, send a question to your coordinator saying exactly when the push will come, then wait for the answer; the owner approves it on their phone. Minimize pushes: keep one authenticated session reusable (SSH ControlMaster/ControlPersist if the local ssh supports it, or a long-lived session) and document how.
- Never store passwords or tokens; never ask for them.
- Keep the model cache, overlays and logs on scratch, not home. Do not touch Project2's files on HPC.
- If Burst/OOD only allows browser access for some step, document the step precisely and ask the coordinator; do not try to automate the browser login.
- Commit your work on your branch with clear messages. Report via worker_done with what works, versions, GPU-minutes used, and anything still blocked.
