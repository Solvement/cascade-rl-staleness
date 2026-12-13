"""Supervise the original seed-fixed training CLI for a single eight-update diagnostic."""
import csv
import hashlib
import json
import math
import os
import signal
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

from cascade.provenance import model_fingerprint, require_pinned_source, file_sha256, QWEN
from hpc.summarize import summarize

TRAIN_BLOB = "0d2c9da33781044fcef8f977504a50d1f9c16ea6"
DATA = Path("data/if_train.jsonl")
DATA_SHA = "514ba66be50175e3e63adfea2004ff1955628c3d3df4fe6f60dd6f71b42ecb02"
CAP_MIB = 36864
SPEC = dict(stage="G0", domain="if", k=1, seed=100, batch=8, microbatch=2, length=2048,
            learning_rate=1e-5, warmup_steps=10, repeat=False, full=False, beta=0,
            vllm_memory=0.30, data_sha256=DATA_SHA, model_sha256=QWEN["sha256"])
VERSIONS = {"vllm": "0.8.5", "torch": "2.6.0+cu124", "trl": "0.18.1",
            "peft": "0.15.2", "transformers": "4.52.4", "accelerate": "1.7.0"}


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def publish(path, payload):
    pending = path.with_suffix(".tmp")
    with pending.open("x", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def preflight():
    source = Path("cascade/train.py").read_bytes()
    blob = hashlib.sha1(f"blob {len(source)}\0".encode() + source).hexdigest()
    check(blob == TRAIN_BLOB and file_sha256(DATA) == DATA_SHA, "Code or IF split drift")
    check(os.environ["VLLM_USE_V1"] == "0", "Require V0")
    check(all(version(k) == v for k, v in VERSIONS.items()), "Package drift")
    model = Path(subprocess.check_output(["bash", "hpc/qwen.sh"], text=True).strip())
    require_pinned_source(model, model_fingerprint(model))
    print("Verified 43cb9a2", blob, DATA_SHA, QWEN["revision"], VERSIONS, flush=True)
    return model


def command(out, model):
    return ["torchrun", "--standalone", "--nproc_per_node=1", "-m", "cascade.train",
            "--data", str(DATA), "--domain", "if", "--stage", "G0", "--output", str(out),
            "--seed", "100", "--k", "1", "--steps", "8", "--save-steps", "8", "--batch", "8",
            "--microbatch", "2", "--length", "2048", "--learning-rate", "1e-5",
            "--vllm-memory", "0.30", "--beta", "0", "--model", str(model)]


def audit_group(rows, offset):
    check(len(rows) == 64 and [r["exposure_id"] for r in rows] == list(range(offset, offset + 64)),
          "Missing or duplicated exposure")
    for i in range(0, 64, 8):
        block = rows[i:i + 8]
        check(len({r["prompt_id"] for r in block}) == 1 and
              all(r["group_id"] == (offset + i) // 8 and r["step"] == offset // 64 + 1
                  and type(r["reward"]) in (int, float) and r["reward"] in (0, 1)
                  and isinstance(r["completion"], str) for r in block), "Broken group or reward")
    check(sum(r["reward"] for r in rows) > 0, "All-zero reward update")


def check_step(row, i, rewards):
    check(row["finite"] and row["step"] == i and row["k"] == 1 and row["seed"] == 100 and
          row["policy_lag"] == 0 and row["reward_count"] == 64 and row["prompt_groups"] == 8
          and row["reward_sum"] == sum(r["reward"] for r in rewards) and row["reward_sum"] > 0
          and math.isclose(row["learning_rate"], (i - 1) * 1e-6, abs_tol=1e-12),
          "Bad step, seed, reward, lag or LR")
    check(all(isinstance(row.get(k), (int, float)) and math.isfinite(row[k]) for k in
              ("loss", "grad_norm", "dapo_loss", "step_elapsed_seconds", "generated_tokens_per_second",
               "step_generated_tokens_per_second", "reward", "entropy", "sampling_kl_k3")),
          "Nonfinite or missing diagnostics")
    check(row["step_elapsed_seconds"] > 0 and row["generated_tokens"] == row["active_tokens"] > 0,
          "Invalid throughput")
    check(row["reference_check_samples"] == 8 and row["reference_check_max_abs"] is not None,
          "Missing frozen-reference checks")
    memory = row["generation_memory"]
    check({"before_wake", "weights_awake", "after_weight_sync", "kv_awake", "after_generate", "after_sleep"}
          <= memory.keys(), "Missing sleep/wake observations")
    check(max(row["peak_reserved_memory_bytes"], *memory.values()) <= CAP_MIB * 2**20,
          "Training memory exceeded 90 percent")
    for j, group in enumerate(row["groups"]):
        block = rewards[j*8:j*8+8]
        check(group["exposure_ids"] == [r["exposure_id"] for r in block] and
              group["prompt_id"] == block[0]["prompt_id"], "Reordered prompt groups")
    check(len(row["groups"]) == 8, "Incomplete update")


class Trace:
    def __init__(self, out):
        self.out = out
        self.metrics = []
        self.samples = []
        self.offsets = {}

    def consume(self, name, final):
        path = self.out / name
        if not path.exists():
            return
        with path.open("rb") as source:
            source.seek(self.offsets.get(name, 0))
            while line := source.readline():
                if not line.endswith(b"\n"):
                    check(not final, f"Truncated {name}")
                    return
                self.offsets[name] = source.tell()
                yield json.loads(line)

    def update(self, final=False):
        for row in self.consume("reward_samples.jsonl", final):
            self.samples.append(row)
            n = len(self.samples)
            if n % 64 == 0:
                audit_group(self.samples[-64:], n - 64)
                if n == 64:
                    # Selection is independent of the reward: exposure IDs 0 through 49.
                    sample = [{**r, "constraint": json.loads(r["target"]),
                               "checker": "cascade.rewards.score_if",
                               "checker_input": r["completion"].rsplit("</think>", 1)[-1].strip()}
                              for r in self.samples[:50]]
                    publish(self.out / "audit50.jsonl", "".join(json.dumps(r, ensure_ascii=False)
                                                              + "\n" for r in sample))
        for row in self.consume("metrics.jsonl", final):
            i = len(self.metrics) + 1
            check_step(row, i, self.samples[(i-1)*64:i*64])
            self.metrics.append(row)
            print("IF8 verified optimizer", i, "reward", row["reward_sum"], "of", row["reward_count"],
                  "seconds", row["step_elapsed_seconds"], "tokens/s", row["step_generated_tokens_per_second"],
                  "LR", row["learning_rate"], "reference", row["reference_post_update_verified"], flush=True)
        if final:
            check(len(self.metrics) == 8 and len(self.samples) == 512, "Incomplete IF8")
            check(self.metrics[-1]["reference_post_update_verified"], "No post-update reference verification")


def seal(out, trace, peak):
    # The trainer publishes cascade_rollout.pt last. Only publish the diagnostic
    # acceptance manifest after validating all checkpoint members and both traces.
    spec = json.loads((out / "run.json").read_bytes())
    check(all(spec[k] == v for k, v in SPEC.items()), "Changed experiment settings")
    checkpoint = out / "checkpoint-8"
    state = json.loads((checkpoint / "trainer_state.json").read_bytes())
    check(state["global_step"] == 8 and state["save_steps"] == 8, "Invalid checkpoint")
    check(json.loads((checkpoint / "adapter_config.json").read_bytes())["r"] == 64, "Changed rank")
    names = ["optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json",
             "adapter_model.safetensors", "adapter_config.json", "checkpoint.json", "cascade_rollout.pt"]
    stats = summarize(trace.metrics, 1, batch=8, lr=1e-5, samples=trace.samples)
    stats.update(job_id=os.environ["SLURM_JOB_ID"], job_peak_mib=peak, diagnostic_only=True,
                 next_exposure=512, verified_checkpoint={k: file_sha256(checkpoint / k) for k in names})
    publish(out / "if8.json", json.dumps(stats, indent=2, allow_nan=False) + "\n")


def main():
    job = os.environ["SLURM_JOB_ID"]
    out = Path("runs") / f"g0-if8-{job}"
    out.mkdir()
    trace = Trace(out)
    subprocess.run(["python", "-u", "hpc/probe_cuda.py"], check=True)
    model = preflight()
    args = command(out, model)
    print("G0 diagnostic only", args, flush=True)
    peak = 0
    with (Path("logs") / f"{job}.gpu.csv").open("x") as stream:
        process = subprocess.Popen(args, start_new_session=True)
        try:
            while True:
                rc = process.poll()
                row = subprocess.check_output(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                               "--format=csv,noheader,nounits"], text=True, timeout=8)
                stream.write(row)
                stream.flush()
                peak = max(peak, int(next(csv.reader([row]))[1]))
                check(peak <= CAP_MIB, f"Device peak {peak} MiB exceeds {CAP_MIB}")
                trace.update(final=rc == 0)
                if rc is not None:
                    check(rc == 0, f"Training exited {rc}")
                    break
                time.sleep(1)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    seal(out, trace, peak)
    print("G0 IF checkpoint-8 sealed. Stop for independent review.", flush=True)


if __name__ == "__main__":
    main()
