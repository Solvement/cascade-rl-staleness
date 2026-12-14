"""Reproduce the A40 timing-only result from the private verified receipt directory.

Use --summary timing.json to replay the public cost decision with Python 3.11+.
Supply the private receipt directory alone to verify the source measurements.
Writes an aggregate-only JSON report to stdout. Never loads model objects.
"""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tarfile

EXPECTED = "09641b4583d2c266bc7474205e0981798b6852692f6312d63c536514c213b807"
TARGETS = {"ifeval": 541, "math500": 500, "gsm8k": 1319, "ifbench": 300, "mmlu_redux": 300}
DOMAINS = {"if": 1024, "math": 1024}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def eq(a, b):
    check(math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-10), "numerical mismatch")


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(folder):
    path = folder / "snapshot-timing.tar.gz"
    receipt = json.loads((folder / "timing-receipt.json").read_bytes())
    lines = (folder / "events.jsonl").read_bytes().splitlines()
    events = [json.loads(line) for line in lines]
    timed = {r["name"]: r for r in events if r["event"] == "timing_only"}
    decision, = (r for r in events if r["event"] == "pre_freeze")
    check(events[-2]["result"] == "minimum_exceeds_17" and not events[-2]["completed"]
          and events[-1]["action"] == "delete", "wrong endpoint")
    check(sha(path) == receipt["sha256"] == EXPECTED, "unexpected tarball")
    check(receipt["release_verified"] and receipt["weights"] and receipt["analysis"] == "timing_only"
          and receipt["bytes"] == path.stat().st_size, "receipt mismatch")
    hashes = {}
    data = {}
    with tarfile.open(path, "r|gz") as tf:
        for m in tf:
            check(m.isfile() and m.name not in hashes, "duplicate or non-file member")
            check(m.name == "inputs.json" or m.name.startswith(("smoke/", "evidence/smoke/")),
                  "unexpected member")
            with tf.extractfile(m) as fd:
                if m.name.endswith(("/terminal.json", "/timing.json", "/metrics.jsonl")):
                    data[m.name] = fd.read()
                    hashes[m.name] = hashlib.sha256(data[m.name]).hexdigest()
                else:
                    hashes[m.name] = hashlib.file_digest(fd, "sha256").hexdigest()
    check(len(hashes) == receipt["files_verified"] == 145, "archive count")
    rows = {}
    for name in ("S1", "I1-k1-s1", "I1-k4-s1", "eval"):
        prefix = "smoke/" + name + "/"
        terminal = json.loads(data[prefix+"terminal.json"])
        check(terminal["status"] == "complete" and terminal["returncode"] == 0
              and terminal["kind"] == "TIMING" and terminal["pilot"] == "pilot-0.6B", "bad terminal")
        for base, key in ((prefix, "files"), ("evidence/"+prefix, "evidence")):
            inventory = {p[len(base):]: h for p, h in hashes.items()
                         if p.startswith(base) and p != prefix + "terminal.json"}
            check(inventory and inventory == terminal[key], "file hash mismatch")
        t = json.loads(data[prefix+"timing.json"])
        check(timed[name]["timing"] == t, "timing changed")
        if name == "eval":
            continue
        check("checkpoint-8/adapter_model.safetensors" in terminal["files"], "absent adapter")
        steps = [json.loads(line) for line in data[prefix+"metrics.jsonl"].splitlines()]
        check([s["step"] for s in steps] == list(range(1, 9)), "step order")
        check(t["kind"] == "TIMING" and t["synthetic"] is False and t["groups_per_step"] == 8
              and t["distinct_samples"] == 512 and all(s["finite"] for s in steps), "not measured")
        k = 4 if name == "I1-k4-s1" else 1
        check([s["generation_policy_step"] for s in steps] == [i//k*k for i in range(8)], "reuse")
        seconds = [s["step_elapsed_seconds"] for s in steps]
        mixed = sum(s["active_groups"] for s in steps)
        generated = sum(s["generated_tokens"] for s in steps)
        peak = max(s["peak_memory_bytes"] for s in steps)/2**30
        reserved = max(s["peak_reserved_memory_bytes"] for s in steps)/2**30
        for value, key in ((statistics.mean(seconds),"mean_step_s"), (mixed,"active_groups"),
                           (generated,"generated_tokens"), (peak,"peak_allocated_gib"),
                           (reserved,"peak_reserved_gib")):
            eq(value, t[key])
        rows[name] = dict(step_seconds=seconds, mean_step_s=statistics.mean(seconds),
                          median_step_s=statistics.median(seconds), mixed_groups=mixed, groups=64,
                          peak_allocated_gib=peak, peak_reserved_gib=reserved,
                          unique_responses=t["distinct_samples"], generated_tokens=generated,
                          rollout_waves=sum(s["generated_tokens"]>0 for s in steps),
                          generation_s=sum(s["generation_seconds"] for s in steps),
                          terminal_s=terminal["elapsed_seconds"], observed_s=timed[name]["elapsed_seconds"])
    t = timed["eval"]["timing"]
    for family, target in [("tasks",TARGETS),("bank",DOMAINS),("kl",DOMAINS)]:
        check(set(t[family]) == set(target), "wrong task names")
        for job, n in target.items():
            check(t[family][job]["n"] == 16 and t[family][job]["full_n"] == n, "wrong sizes")
    measured = dict(training=rows, evaluation=t, eval_observed_s=timed["eval"]["elapsed_seconds"],
                    copy_upper_s=decision["elapsed_s"]-timed["eval"]["elapsed_s"])
    forecast = project(measured)
    for n, plan in forecast.items():
        eq(plan["usd"],decision["forecast"]["projected_usd"][n])
        check(plan["usd"] > 17, "should have passed cost screen")
    check(decision["forecast"]["pairs"] is None, "unexpected freeze")
    return dict(pilot="pilot-0.6B", kind="TIMING", gpu="A40 48 GB", measurements=measured,
                projected_plans=forecast, decision="minimum_exceeds_17", frozen_pairs=None,
                completed_pairs=[], s1_gate="not_evaluated", paired_effects=None,
                timing_archive_sha256=EXPECTED, verified_members=len(hashes))


def project(m):
    """Rebuild both totals using only step means, elapsed times and panel timings."""
    def train(label, n):
        x = m["training"][label]
        return n*x["mean_step_s"] + max(0,x["observed_s"]-sum(x["step_seconds"]))
    t = m["evaluation"]
    costs = {k:r["full_n"] * r["seconds"] / r["n"] for k,r in t["tasks"].items()}
    extra = max(0, max(t["total_seconds"],m["eval_observed_s"]) -
                sum(t[f+"_load_seconds"] for f in ["eval","bank","kl"]) -
                sum(r["seconds"] for group in ("tasks","bank","kl") for r in t[group].values()))
    full = extra+t["eval_load_seconds"]+sum(costs.values())
    mid = extra+t["eval_load_seconds"]+costs["ifeval"]+costs["math500"]
    kl = t["kl_load_seconds"] + sum(64*r["seconds"] for r in t["kl"].values())
    bank = extra+t["bank_load_seconds"] + sum(64*r["seconds"] for r in t["bank"].values())
    plans = {}
    for pairs in (2,3):
        arms = 2*pairs
        check(m["copy_upper_s"] * (15+18*arms)/3 * 1.1 < 9000, "verify close reserve")
        parts = dict(first_hour=3600, s1_training=train("S1",96), merge=240,
                     i1_training=pairs*(train("I1-k1-s1",144)+train("I1-k4-s1",144)),
                     full_panels=(2+arms)*full, middle_panels=8*arms*mid,
                     reference_bank=bank, kl=(1+arms*9)*kl, diagnostic=400,
                     exports=300*(1+arms), close=9000)
        hours=sum(parts.values())/3600
        usd=hours*(.59+240*.10/(28*24))
        plans[str(pairs)] = dict(component_s=parts,hours=hours,usd=usd,excess_over_17_usd=usd-17)
    return plans


def from_summary(path):
    source = json.loads(path.read_bytes())
    check(source["kind"] == "TIMING" and source["timing_archive_sha256"] == EXPECTED,
          "unexpected input")
    m = source["measurements"]
    for row in m["training"].values():
        check(len(row["step_seconds"]) == 8, "expected eight steps")
        eq(statistics.mean(row["step_seconds"]), row["mean_step_s"])
    plans = project(m)
    for n, plan in plans.items():
        for key in ("hours", "usd", "excess_over_17_usd"):
            eq(plan[key], source["projected_plans"][n][key])
    check(min(p["usd"] for p in plans.values()) > 17 and source["frozen_pairs"] is None
          and source["completed_pairs"] == [] and source["paired_effects"] is None
          and source["decision"] == "minimum_exceeds_17", "wrong stop decision")
    return {"forecast": plans, "decision": source["decision"]}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summary":
        report = from_summary(Path(sys.argv[2]))
    elif len(sys.argv) == 2:
        report = run(Path(sys.argv[1]))
    else:
        raise SystemExit("Expected --summary timing.json or a private receipt directory")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))

