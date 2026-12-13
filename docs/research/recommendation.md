# Recommendation (2026-12-11): retention cost of rollout reuse in cascaded RL

Sources merged: paper.md, literature.md, github.md (Claude group); Project3-GCSD neurips-read d9b487f docs/research/cascade-codex.md (Codex group).

Topic: In a two-stage GRPO cascade (stage 1 skill, then stage 2 skill), does reusing each rollout batch for k gradient steps (k = 1, 2, 4, 8; k > 1 is what async/off-policy RL systems do for throughput) make the model forget the stage-1 skill at matched stage-2 gain? Does forward KL from the stage-1 policy, measured on stage-2 prompts (RL's Razor), predict that forgetting with one curve across k?

Why: Cascade uses strict on-policy (k = 1; importance ratio 1, so clipping variants are inert) and credits it for stability. ScaleRL (Meta, 2510.13786) finds off-policy k up to 8 free, but only on the trained domain. RL's Razor (2509.04259) states off-policy was not studied. Staleness papers (M2PO 2510.01161, PACE 2609.36830, 2607.01083) study stability/collapse, not retention of earlier skills. Search on 2026-12-11 found no staleness-vs-retention study.

Plan sketch: baseline = reproduce IFEval 70.8 / 50.1 / 90.4 on released 8B SFT/RLHF/IFRL checkpoints (inference) + KL between them; small cascade with verl, Qwen3-1.7B or Qwen2.5-1.5B-Instruct (LoRA fallback), IF then Math (fallback pair Coding+IF). Investigations: k sweep x 3 seeds; KL penalty to stage-1 policy as a cheaper fix; optional clip variants at k = 8. Also measure tokens/s per k to give a retention-vs-throughput curve. ~95 A100-h, ~125 with baseline, of ~288 available. Day-1 kill: 30 stage-2 steps at k = 8; kill or switch pair if stage-1 drop < 2x seed std.

Backups: (1) RLHF-stage IFEval collapse: does the 72B reward model prefer instruction-breaking answers (best-of-8 by RM vs random, per instruction type)? Inference only, 55-70 A100-h, RM streaming on 40 GB is the risk. (2) Codex: try failed test cases first on sibling programs in Code RL verification; >=15% verifier CPU, >=5% step time, identical rewards; depends on verification being on the critical path.
