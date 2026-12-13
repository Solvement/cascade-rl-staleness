# Does rollout staleness in cascaded GRPO cause forgetting?

NYU Deep Learning, Project 3. Qwen3-1.7B is trained with GRPO in two stages:
instruction-following RL (IF-RL), then math RL. The question: when the math stage
reuses each rollout batch for k > 1 updates (stale, off-policy rollouts), does the
model lose more of its IF skill than with fresh rollouts (k = 1) at matched math gain?
Does forward KL to the stage-1 model predict that loss?

> This is a snapshot of a private working repository, not its development history.
> Local absolute paths in review notes are replaced with "research notes (not in repo)".

## Status

- Plan frozen at v2.2 (`docs/plan/PLAN.md`).
- CPU toy model done (`docs/toy/README.md`). In the toy, k = 8 retained slightly *more*
  of the stage-1 skill than k = 1 (+0.63 pp, 95% CI +0.47 to +0.80).
- Analysis pipeline validated on synthetic data only.
- **GPU results for Qwen3-1.7B are pending.** The report draft has no empirical claims yet.

## Layout

| Path | Contents |
|---|---|
| `docs/plan/` | Canonical plan (`PLAN.md`), changelog, decisions, run ledger; `history/` keeps superseded versions |
| `docs/research/` | Literature and related-code survey |
| `docs/reviews/` | External reviews of the plan and HPC runs |
| `toy/`, `docs/toy/` | CPU toy model of cascaded GRPO, committed logs, figures, write-up |
| `analysis/`, `docs/analysis.md` | Offline analysis (retention at matched gain, KL prediction), synthetic fixtures |
| `cascade/`, `docs/{train,eval,data,b0}.md` | GRPO training, rewards, data filters, evaluation, KL measurement |
| `hpc/`, `docs/g0/` | NYU Burst (Slurm) job scripts and run evidence |
| `tests/` | Tests for `cascade/` and `hpc/` |
| `report/` | NeurIPS-format report draft (`main.tex`, `main.pdf`) |
| `scripts/publish_snapshot.sh` | Rebuilds this snapshot from the private repo |

## Run the CPU toy

Python 3.10+ with PyTorch, NumPy and Matplotlib. No GPU, downloads or model weights.

```sh
python -m unittest toy.test_toy -v
python -m toy.analyze docs/toy/runs.jsonl.gz runs/from-log   # recompute report from committed logs
python -m toy.train                                         # four pilot runs, a few seconds
python -m toy.train --sweep runs/fresh.jsonl.gz             # full 288-run sweep (~4 min CPU)
```

## Run the tests

```sh
python -m unittest discover -s analysis -t . -v   # analysis: NumPy + SciPy only
python -m unittest toy.test_toy -v                # toy: PyTorch on CPU
pip install -r requirements-core.txt && pytest tests   # cascade/ and hpc/ (full ML stack)
```

GPU training runs on NYU Burst; see `hpc/README.md`.
