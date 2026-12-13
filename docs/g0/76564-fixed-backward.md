# Fixed backward check after the 76564 comparison

## Conditions recorded before dispatch

The first logged difference between the two uninterrupted prefixes is the step 4 gradient norm. Step 3 weights, buffers and random states were never checkpointed. The request trace retains the token IDs, request seeds, prompt digests and truncation flags. It lacks the per-token vLLM sampling log probabilities. At k=1 the checkpoint has no pending rollout. The original step 4 gradient and the internal state of its kernels cannot be reconstructed from these records.

Use the nearest available trained checkpoint, Full-1 update 8, with its own stored RNG. Check every file in the pinned manifest before loading the trusted RNG file. Check both the PEFT state and the full policy against the recorded boundary before step 9. Record the buffers of this reloaded policy separately since nonpersistent buffers have no historical hash. Reuse Full-1 step 4 in exposure order 192 through 255. Verify all 64 request seeds, rendered prompt token hashes, decoded answers, targets, reward replays, group order and active token denominator. No prompts or raw completions enter the public report.

Use the pinned Qwen3-1.7B BF16 base and rank 64 adapter in training mode, with non-reentrant gradient checkpointing. The model is unchanged across repeats. The real completion tokens and reconstructed masks and group advantages stay fixed. Calculate old log probabilities once at the frozen weights, set the unavailable sampling log probabilities equal to them and therefore fix the sampling correction to one. Apply the same token objective, group scaling, epsilon 0.2, beta zero and full-step DAPO denominator. This is a mechanism check with a proxy correction. It makes no claim of exact reproduction of either prefix.

1. Run three independent backwards on the first microbatch with nonzero advantage.
2. Run three independent passes accumulating the 32 original microbatches of two completions each.

At each start, clear gradients, restore buffers and Python, NumPy, PyTorch CPU and CUDA RNG states, and check policy, input, buffer, training-mode and RNG hashes. No optimizer, generation, sampling, vLLM weight synchronization or gradient clipping is used. Record objective inputs, selected log probabilities and entropy, loss, each incoming leaf gradient and each accumulated gradient before clipping. Compute the normal PyTorch norm three times on the same tensors and independently sum FP64 squared elements in contiguous order by sorted parameter name on CPU with a final `math.fsum`. Preserve every result including identical ones. Compare hashes exactly against the first pass within each condition. A changed incoming gradient with matching recorded forward observables localizes a discrepancy to the observable backward path. It does not identify its first internal operation. Hooks, cloning, synchronization and the absence of vLLM can change allocation and scheduling.

Implementation and CPU checks are in `4955637`. The diagnostic runs in an isolated directory with the training source from `7a63719`. Its output directory is single use. Neither a matching nor a differing result changes the strict failure of 76564.

## Stage 2 continuity proposal pending research approval

The current `hpc/submit.sh` forwards `RESUME=1`. The parser, `validate_stage2`, and checkpoint loading path in `cascade.train` permit resume with matching provenance. The execution event records start, end, job and resume fields. It does not independently anchor the content of every step. A contiguous sequence spliced after update 64 between two k=4, seed 5 runs sharing the same model, configuration and S1 source could still satisfy those checks.

If continuous training is approved, reject resume at the shell, parser, protocol validation and trainer checkpoint boundary for P1, I1, I2 and R. Require a new empty run directory and one exclusive start record before any updates. Permit same-ID requeues only before the sole batch. Reject an already populated directory even if a requested endpoint appears to exist.

For interchange use SHA-256 over canonical sorted compact JSON and hash raw file bytes separately. The minimum proposed records are:

* A cell ID covering protocol, S1 source and model, math pool, stage, k and seed. An independent chronological ledger assigns an attempt ID covering the cell, ordinal, unique nonce and allocation identity. The allocation record includes job, parent DBIndex, batch association, start and restart count.
* A single start record binding the attempt, executable digest, process identity, base and initialized adapter hashes, zero optimizer progress, zero data cursor, RNG digests and null resume. This is the chain anchor.
* Each metric and checkpoint carries the attempt ID and update number. At generation time independently preserve an ordered chain over the previous digest, attempt ID, step, original metric and corresponding reward block byte hashes, and checkpoint manifest hash at every eighth update or explicit null. Record ordered exposure IDs and the rollout reference for deliberate R reuse. A digest reconstructed only after the run cannot prove continuity.
* The end record binds the last digest, expected count, log hash and raw job and batch accounting. Verify all links against the independent retained record and join evaluations to the corresponding checkpoint identity. Reject foreign IDs, rewritten IDs with disagreeing independent hashes, missing links or multiple starts. Keep failed chains, exit evidence and attempt order. A technical retry starts from zero under a new attempt ID. Select the first valid complete attempt before examining scores.

No Stage 2 entrypoint or acceptance rule has changed.
