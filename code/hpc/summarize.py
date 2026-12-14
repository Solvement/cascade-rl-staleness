"""Check a complete v2.1 rollout trace and summarize single-device measurements."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def audit(rows, k, *, repeat=False, batch=8, lr=1e-5, samples=None):
    if k not in (1, 2, 4, 8) or (repeat and k != 8) or not rows or len(rows) % k:
        raise ValueError("Expected complete waves for a supported schedule")
    unique, order = set(), []
    generated = {}
    if samples is not None:
        generated = {r["exposure_id"]: r for r in samples}
        if len(generated) != len(samples):
            raise ValueError("Duplicate generated sample")
    for i, row in enumerate(rows):
        lag = i % k
        wave = rows[i-lag:i-lag+k]
        expected = (i+1, i//k+1, i-lag, lag, lag+1 if repeat else 1)
        actual = tuple(row[key] for key in ("step", "rollout", "generation_policy_step", "policy_lag", "reuse"))
        if actual != expected or not math.isclose(row["learning_rate"], lr * min(i/10, 1)):
            raise ValueError(f"Wrong schedule at step {i+1}")
        if not all(math.isfinite(row[field]) for field in (
                "entropy", "dapo_loss", "reward", "clip_fraction", "grad_norm", "ppo_ratio_mean",
                "sampling_abs_logp_gap", "sampling_kl_k3", "is_correction_mean")):
            raise ValueError(f"Nonfinite statistic at step {i+1}")
        if not lag:
            fresh = wave[:1] if repeat else wave
            if row["generated_tokens"] != sum(r["active_tokens"] for r in fresh):
                raise ValueError("Generated and consumed tokens disagree")
        elif row["generated_tokens"]:
            raise ValueError("Unexpected generation in the middle of a wave")
        if repeat and any(row[key] != wave[0][key] for key in ("groups", "reward_sum", "active_tokens")):
            raise ValueError("Repeated samples changed within a wave")
        count = batch * 8
        if (len(row["groups"]) != batch or row["prompt_groups"] != batch or row["reward_count"] != count
                or not math.isclose(row["reward_sum"], row["reward"] * count, abs_tol=1e-6)
                or row["dapo_tokens"] != row["active_tokens"] or row["active_tokens"] <= 0):
            raise ValueError(f"Invalid reduction at step {i+1}")
        step = i-lag if repeat else i
        rewards = []
        for offset, group in enumerate(row["groups"]):
            gid = step * batch + offset
            ids = list(range(8*gid, 8*gid+8))
            if group["group_id"] != gid or group["exposure_ids"] != ids:
                raise ValueError(f"Group split or reordered at step {i+1}")
            order.append(group["prompt_id"])
            unique.update(ids)
            if samples is not None:
                for sid in ids:
                    sample = generated[sid]
                    if (sample["prompt_id"], sample["group_id"], sample["first_exposure_step"]) != (
                            group["prompt_id"], gid, step+1):
                        raise ValueError("Trace differs from generated sample")
                    rewards.append(sample["reward"])
        if samples is not None and not math.isclose(sum(rewards), row["reward_sum"], abs_tol=1e-6):
            raise ValueError("Raw reward sum differs from generated samples")
    if samples is not None and set(generated) != unique:
        raise ValueError("Unused generated samples")
    if len(unique) != len(rows) * batch * 8 // (k if repeat else 1):
        raise ValueError("Incorrect number of distinct samples")
    return order, len(unique)


def summarize(rows, k, *, peer=None, **kwargs):
    order, n = audit(rows, k, **kwargs)
    if peer is not None:
        if kwargs.get("repeat") or audit(peer, 1, batch=kwargs["batch"], lr=kwargs["lr"])[0] != order:
            raise ValueError("Primary prompt streams or budgets differ")
    stats = {
        "k": k, "repeat": kwargs.get("repeat", False), "steps": len(rows),
        "groups_per_step": rows[0]["prompt_groups"], "distinct_samples": n,
        "rewards_by_step": [r["reward"] for r in rows],
        "active_groups": sum(r["active_groups"] for r in rows),
        "truncation": mean(r["completions/clipped_ratio"] for r in rows),
        "active_tokens": sum(r["active_tokens"] for r in rows),
        "generated_tokens": sum(r["generated_tokens"] for r in rows),
        "reference_verified": rows[-1].get("reference_post_update_verified"),
        "reference_max_error": rows[-1].get("reference_post_update_max_abs"),
    }
    for key in ("sampling_abs_logp_gap", "sampling_kl_k3", "is_capped_fraction", "clip_fraction"):
        stats[key] = sum(r[key]*r["active_tokens"] for r in rows) / stats["active_tokens"]
    if "step_elapsed_seconds" in rows[0]:
        durations = [row["step_elapsed_seconds"] for row in rows]
        if not all(math.isfinite(t) and t > 0 for t in durations):
            raise ValueError("Invalid update timing")
        stats.update(
            mean_step_s=mean(durations), median_step_s=median(durations),
            generated_tokens_per_wall_s=stats["generated_tokens"] / sum(durations),
            generated_tokens_per_decode_s=stats["generated_tokens"] / sum(r["generation_seconds"] for r in rows),
            peak_allocated_gib=max(r["peak_memory_bytes"] for r in rows) / 2**30,
            peak_reserved_gib=max(r["peak_reserved_memory_bytes"] for r in rows) / 2**30,
            peak_by_phase_gib={key: max(r["generation_memory"][key] for r in rows
                                        if r["generation_memory"]) / 2**30
                               for key in rows[0]["generation_memory"]},
        )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--samples", type=Path, help="reward_samples.jsonl")
    parser.add_argument("--peer", type=Path, help="metrics.jsonl for the k=1 arm")
    parser.add_argument("--gpu", type=Path, help="logs/JOBID.gpu.csv for the entire allocation")
    args = parser.parse_args()
    stats = summarize(read_rows(args.metrics), args.k, repeat=args.repeat, batch=args.batch, lr=args.lr,
                      peer=read_rows(args.peer) if args.peer else None,
                      samples=read_rows(args.samples) if args.samples else None)
    if args.gpu:
        with args.gpu.open() as source:
            stats["job_peak_mib"] = max(int(row[1]) for row in csv.reader(source))
    print(json.dumps(stats, indent=2, allow_nan=False))
