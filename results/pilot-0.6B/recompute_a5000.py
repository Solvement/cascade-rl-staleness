"""Replay the pilot-0.6B e513 timing decision, independent of the controller.

Python 3.11+. Only aggregate timing and count fields are exported.
This code never imports model libraries or deserializes checkpoints.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import tarfile

ARCHIVE = "4758d679114de4042affdf6b8b3bd7c0ffb192ead39c88a2b8c30af19f76acc9"
PACKAGE = "5e2b627f919118fd27d9eca1bfa414973441a796849b9aef0c692a0a404d7a2e"
PROBES = ("S1", "I1-k1-s1", "I1-k4-s1")
TASKS = {
    "ifeval": 541,
    "math500": 500,
    "gsm8k": 1319,
    "ifbench": 300,
    "mmlu_redux": 300,
}
BANK = {"math": 1024, "if": 1024}
HOURLY = 0.27 + 240 * 0.10 / (28 * 24)
BEFORE_REVISION = 0.4091849167
BEFORE_NEW_POD = 0.4216290834
USED_S = 347
OFFSET = max(BEFORE_REVISION, BEFORE_NEW_POD - USED_S * HOURLY / 3600)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(a, b):
    require(math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-10), "inconsistent measurement")


def validate_inventory(folder):
    receipt = json.loads((folder / "timing-receipt.json").read_bytes())
    archive = folder / "snapshot-timing.tar.gz"
    with archive.open("rb") as src:
        require(
            hashlib.file_digest(src, "sha256").hexdigest()
            == ARCHIVE
            == receipt["sha256"],
            "wrong archive",
        )
    require(
        receipt["weights"]
        and receipt["release_verified"]
        and receipt["analysis"] == "timing_only"
        and receipt["bytes"] == archive.stat().st_size,
        "timing receipt incomplete",
    )
    hashes, raw = {}, {}
    with tarfile.open(archive, "r|gz") as tf:
        for member in tf:
            p = member.name
            require(
                member.isfile()
                and p not in hashes
                and (p == "inputs.json" or p.startswith(("smoke/", "evidence/smoke/"))),
                "unknown archive layout",
            )
            with tf.extractfile(member) as src:
                if p.endswith(("/timing.json", "/terminal.json", "/metrics.jsonl")):
                    raw[p] = src.read()
                    hashes[p] = hashlib.sha256(raw[p]).hexdigest()
                else:
                    hashes[p] = hashlib.file_digest(src, "sha256").hexdigest()
    require(len(hashes) == receipt["files_verified"] == 145, "file count")
    for label in (*PROBES, "eval"):
        prefix = "smoke/" + label + "/"
        term = json.loads(raw[prefix + "terminal.json"])
        require(
            term["status"] == "complete"
            and term["returncode"] == 0
            and term["kind"] == "TIMING"
            and term["pilot"] == "pilot-0.6B",
            "incomplete probe",
        )
        for base, key in ((prefix, "files"), ("evidence/" + prefix, "evidence")):
            items = {
                k[len(base) :]: h
                for k, h in hashes.items()
                if k.startswith(base) and k != prefix + "terminal.json"
            }
            require(items and items == term[key], "hash mismatch")
        if label != "eval":
            require(
                "checkpoint-8/adapter_model.safetensors" in term["files"],
                "missing adapter",
            )
    return raw


def archive_summary(folder):
    raw = validate_inventory(folder)
    records = [
        json.loads(s) for s in (folder / "events.jsonl").read_bytes().splitlines()
    ]
    (start,) = (e for e in records if e["event"] == "armed")
    (screen,) = (e for e in records if e["event"] == "pre_freeze")
    require(
        start["revision"] == "e513"
        and start["gpu"] == "RTX A5000"
        and start["input_sha256"] == PACKAGE,
        "incorrect device or software",
    )
    m = start["meter"]
    same(m["prior_usd"], OFFSET)
    same(m["gpu_usd_h"] + m["disk_usd_gb_month"] * m["total_disk_gb"] / 672, HOURLY)
    same(m["extra_usd"], 0)
    timed = {e["name"]: e for e in records if e["event"] == "timing_only"}
    training = {}
    for name in (*PROBES, "eval"):
        prefix = "smoke/" + name + "/"
        t = json.loads(raw[prefix + "timing.json"])
        require(t == timed[name]["timing"], "controller and timing data differ")
        if name == "eval":
            continue
        steps = [json.loads(s) for s in raw[prefix + "metrics.jsonl"].splitlines()]
        k = 4 if name == PROBES[2] else 1
        require(
            t["kind"] == "TIMING"
            and t["synthetic"] is False
            and t["groups_per_step"] == 8
            and t["distinct_samples"] == 512
            and all(s["finite"] for s in steps)
            and [s["step"] for s in steps] == list(range(1, 9)),
            "unverified probe",
        )
        require(
            [s["generation_policy_step"] for s in steps]
            == [i // k * k for i in range(8)],
            "rollout wave schedule changed",
        )
        seconds = [s["step_elapsed_seconds"] for s in steps]
        row = dict(
            mean_step_s=statistics.mean(seconds),
            median_step_s=statistics.median(seconds),
            active_groups=sum(s["active_groups"] for s in steps),
            generated_tokens=sum(s["generated_tokens"] for s in steps),
            peak_allocated_gib=max(s["peak_memory_bytes"] for s in steps) / 2**30,
            peak_reserved_gib=max(s["peak_reserved_memory_bytes"] for s in steps)
            / 2**30,
        )
        for key in (
            "mean_step_s",
            "active_groups",
            "generated_tokens",
            "peak_allocated_gib",
            "peak_reserved_gib",
        ):
            same(row[key], t[key])
        term = json.loads(raw[prefix + "terminal.json"])
        training[name] = dict(
            row,
            step_s=seconds,
            generation_s=[s["generation_seconds"] for s in steps],
            groups=64,
            observed_s=timed[name]["elapsed_seconds"],
            terminal_s=term["elapsed_seconds"],
        )
    ev = timed["eval"]["timing"]
    clean = {
        key: ev[key]
        for key in (
            "total_seconds",
            "kl_load_seconds",
            "bank_load_seconds",
            "eval_load_seconds",
        )
    }
    for band, counts in (("tasks", TASKS), ("bank", BANK), ("kl", BANK)):
        clean[band] = {
            name: {k: ev[band][name][k] for k in ("seconds", "n", "full_n", "tokens")}
            for name in counts
        }
    measures = dict(
        training=training,
        evaluation=clean,
        eval_observed_s=timed["eval"]["elapsed_seconds"],
        copy_upper_s=screen["elapsed_s"] - timed["eval"]["elapsed_s"],
    )
    decision = project(measures)
    recorded = screen["forecast"]
    for key, plan in decision["alternatives"].items():
        same(plan["usd"], recorded["projected_usd"][key])
    require(
        (decision["pairs"], decision["schedule"])
        == (recorded["pairs"], recorded["schedule"]),
        "mismatched cost decision",
    )
    return dict(
        pilot="pilot-0.6B",
        kind="TIMING",
        gpu="RTX A5000",
        archive_sha256=ARCHIVE,
        verified_members=145,
        measurements=measures,
        pre_freeze=decision,
    )


def project(x):
    """Recompute the cost-only screen at the 3,600 second boundary."""

    def training(name, updates):
        row = x["training"][name]
        times = row["step_s"]
        require(
            len(times) == 8
            and min(times) > 0
            and 0 <= row["active_groups"] <= row["groups"] == 64,
            "invalid step counts",
        )
        same(statistics.mean(times), row["mean_step_s"])
        same(statistics.median(times), row["median_step_s"])
        overhead = max(0, max(row["observed_s"], row["terminal_s"]) - sum(times))
        return updates * statistics.mean(times) + overhead

    ev = x["evaluation"]
    measured = sum(ev[key + "_load_seconds"] for key in ("bank", "eval", "kl"))
    for section, sizes in (("tasks", TASKS), ("kl", BANK), ("bank", BANK)):
        require(ev[section].keys() == sizes.keys(), "incomplete task list")
        for key, n in sizes.items():
            row = ev[section][key]
            require(
                row["n"] == 16 and row["full_n"] == n and row["seconds"] > 0,
                "wrong panel size",
            )
            measured += row["seconds"]
    overhead = max(0, max(x["eval_observed_s"], ev["total_seconds"]) - measured)
    panel = {k: n * ev["tasks"][k]["seconds"] / 16 for k, n in TASKS.items()}
    full = ev["eval_load_seconds"] + overhead + sum(panel.values())
    middle = ev["eval_load_seconds"] + overhead + panel["ifeval"] + panel["math500"]
    bank = (
        ev["bank_load_seconds"]
        + overhead
        + 64 * sum(r["seconds"] for r in ev["bank"].values())
    )
    kl = ev["kl_load_seconds"] + 64 * sum(r["seconds"] for r in ev["kl"].values())
    plans = {}
    choice = (None, None)
    for key, pairs, n_mid in (("3", 3, 8), ("2", 2, 8), ("sparse_2", 2, 1)):
        runs = 2 * pairs
        copies = 3 + 12 + 18 * runs
        require(0 < x["copy_upper_s"] * copies * 1.1 / 3 < 9000, "check export reserve")
        parts = dict(
            first_hour=3600,
            s1=training("S1", 96),
            merge=240,
            bank=bank,
            probe=400,
            math=pairs * (training(PROBES[1], 144) + training(PROBES[2], 144)),
            five_task=(2 + runs) * full,
            two_task=runs * n_mid * middle,
            kl=(1 + runs * (n_mid + 1)) * kl,
            transfers=300 * (1 + runs),
            close=9000,
        )
        hours = sum(parts.values()) / 3600
        usd = OFFSET + hours * HOURLY
        plans[key] = dict(hours=hours, usd=usd, components_s=parts)
        if choice[0] is None and usd <= 17:
            choice = (pairs, "full" if n_mid == 8 else "sparse")
    return dict(
        alternatives=plans,
        pairs=choice[0],
        schedule=choice[1],
        estimated_hourly_usd=HOURLY,
        prior_usd=OFFSET,
        prior_window_s=USED_S,
    )


def compare(actual, reported):
    # Python versions can differ in the last bit when adding elapsed times.
    if isinstance(actual, dict):
        require(actual.keys() == reported.keys(), "forecast fields differ")
        for key, value in actual.items():
            compare(value, reported[key])
    elif type(actual) is float:
        same(actual, reported)
    else:
        require(
            type(actual) is type(reported) and actual == reported, "forecast changed"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--summary", type=Path)
    inputs.add_argument("--receipts", type=Path)
    args = parser.parse_args()
    if args.summary:
        record = json.loads(args.summary.read_bytes())
        require(
            record["kind"] == "TIMING" and record["archive_sha256"] == ARCHIVE,
            "wrong source",
        )
        result = project(record["measurements"])
        compare(result, record["pre_freeze"])
    else:
        result = archive_summary(args.receipts)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
