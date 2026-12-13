# Project3 on NYU Cloud Bursting

Use the course association `cs_gy_6923-2026fa`. The owner signs into [Burst Open OnDemand](https://ood.burst.hpc.nyu.edu/) over NYU VPN. Launch Jupyter Notebook on `n2c48m24` with zero GPUs. In its file browser open New → Terminal. The commands below assume the checkout is in `$SCRATCH/Project3`, with all job output, model cache, datasets and overlays private to that directory.

## Setup and accounting

```bash
cd "$SCRATCH/Project3"
mkdir -p logs
bash hpc/check_jobs.sh
sbatch --no-requeue hpc/setup.sbatch
```

The setup job makes a sparse copy of the existing course overlay and mounts just that copy read-write under the CUDA 12.6.2 image. Wait for setup to exit before any subsequent read-only mounts. See `logs/JOBID.out`, `logs/environment.txt`, [the resolved Linux environment](burst-py311.lock) and [data checksums](data.sha256). Setup checks the [Qwen snapshot](cache_model.py), prepares the official benchmark assets before decontamination, and verifies six split files. [Data and audits](../docs/data.md) and [evaluation](../docs/eval.md) describe the offline assets. The 8B timing bundle is a separate CPU download.

The inherited Python 3.11 environment already has PyTorch 2.6.0+cu124. [vLLM 0.8.5](https://github.com/vllm-project/vllm/blob/v0.8.5/requirements/cuda.txt) pins the corresponding PyTorch release and [supports Qwen3](https://github.com/vllm-project/vllm/blob/v0.8.5/vllm/model_executor/models/registry.py). Transformers 4.52.4 includes [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B). [TRL 0.18.1](https://github.com/huggingface/trl/blob/v0.18.1/trl/trainer/grpo_trainer.py) provides GRPOTrainer, iteration counts, generation batching and the Transformers optimization loop. Its stock `_prepare_inputs` calls `shuffle_tensor_dict` on individual responses. [Installed source checks](../docs/g0/installed-source.txt) record the exact line and file hashes. Cascade overrides the sampler and that preparation path to preserve eight-response groups. It owns the colocated V0 worker, level-1 sleep, sampler log probabilities, token normalization and bias correction. See [training semantics and tests](../docs/train.md).

Every GPU job requests one A100 via `gpu.sbatch`. Long work goes through Slurm. GPU containers run offline. Burst can override `--no-requeue`. The current G0 segment uses [the independent CPU guard](g0_segment.py). It starts before the GPU request, binds one ID and stays live through batch execution. The old startup-only scripts `guard.sh` and `g0_guard_submit.sh` describe historical jobs only. Check `squeue -u "$USER"`, `sacct -DX`, `sshare` and [the ledger](../docs/plan/LEDGER.md) before any decision. A blank batch log can still incur cost.

## Diagnostics

The G0 model is a standalone diagnostic merge, without any claim about S1. Supply the path to the diagnostic adapter trained or restored on the local snapshot. The merge job tests eight teacher-forced cases. It saves the model inside the project directory. S1 and the merge job use the identical absolute path from `bash hpc/qwen.sh` and verify all nine [pinned files](../cascade/qwen3.json). The CPU regression restores the earlier repo-ID diagnostic delta to the local base without training, then calls the merge template with Python networking blocked.

```bash
sbatch --no-requeue hpc/offline_merge_check.sbatch runs/G0-k8-s42-b0/checkpoint-10 runs/diagnostic-merged
```

See [the segment procedure](../docs/g0/segment.md) for the single 60-minute diagnostic and its limits. The full filter requires a separate decision.

G0 uses unfiltered math candidates for engineering measurements. The filter applies to the frozen original Qwen3 base. It resumes from committed SQLite batches if interrupted. Verify the full published result with `python3 hpc/verify_filter.py data` before any math campaign. Partial yield estimates cannot pass G0. To audit a completed pair from one allocation use

```bash
d=runs/g0-JOBID
python3 hpc/summarize.py "$d/k1/metrics.jsonl" --k 1 --samples "$d/k1/reward_samples.jsonl" --gpu logs/JOBID.gpu.csv
python3 hpc/summarize.py "$d/k8/metrics.jsonl" --k 8 --samples "$d/k8/reward_samples.jsonl" --peer "$d/k1/metrics.jsonl"
```

For the separate [B0 timing check](../docs/b0.md) prepare the pinned IFRL checkpoint first. Only the 32-prompt timing subset is authorized in the segment.

```bash
sbatch -A cs_gy_6923-2026fa -p n2c48m24 -c 4 --mem=12G --time=01:00:00 \
  --no-requeue -o logs/%j.out --wrap='bash hpc/container.sh cpu python -m cascade.b0 prepare'
# After successful preparation
sbatch --no-requeue --time=00:16:00 -J E0-b0-time hpc/gpu.sbatch \
  python -m cascade.b0 time --output-dir runs/b0-time
```

## Future templates

These commands print the job specifications. Only append `--run` after gate approval and choose `BATCH` from the capacity decision. Specify `RESUME=1` for a matching interrupted run. Use `RUN_NAME` for a fresh output location. Changed semantics invalidate existing checkpoints.

```bash
bash hpc/submit.sh S1
# Once authorized and trained, merge the S1 endpoint with hpc/merge.sbatch.
# sbatch --no-requeue hpc/merge.sbatch runs/v21-S1-k1-s100-b8/checkpoint-96 runs/S1-merged
export MODEL=runs/S1-merged
SEED=101 K=8 bash hpc/submit.sh P1
SEED=1 K=2 bash hpc/submit.sh I1
SEED=2 bash hpc/submit.sh I2
SEED=2 bash hpc/submit.sh R
```

Protocol v2.1 requires checkpoints every eight completed updates. P1 ends at 48 and the main arms at 144. Evaluate the shared merged endpoint at step zero, then every 16 updates. S1 is provisionally 96 updates, seed 100. Use the merged endpoint for its score. P1 is gated on the S1 gain and a separate budget decision. No template automatically advances to another stage.

S1 requests four hours at b=8, six at b=16 and nine at b=32. The partition advertises unlimited MaxTime, and Slurm accepted a nine-hour test-only request on December 12 UTC. Replace these estimates with `WALLTIME=HH:MM:SS` from the measured update time plus startup and checkpoint overhead. Recheck account and partition limits on the submission day. Other templates default to four hours and accept the same override.
