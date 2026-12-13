"""Single read-only snapshot for the course A100 partition. No submission or polling."""
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime
from itertools import groupby
from pathlib import Path

PART = "c12m85-a100-1"
ACCOUNT = "cs_gy_6923-2026fa"
POOL = {f"b-19-{i}" for i in range(1, 401)}


def slurm(*argv):
    return subprocess.check_output(argv, text=True).splitlines()


def hostlist(names):
    ids = sorted(int(name.rsplit("-", 1)[1]) for name in names)
    chunks = []
    for _, group in groupby(enumerate(ids), key=lambda pair: pair[1] - pair[0]):
        run = [str(i) for _, i in group]
        chunks.append(run[0] if len(run) == 1 else f"{run[0]}-{run[-1]}")
    return "b-19-[" + ",".join(chunks) + "]"


def choose(nodes, info, running, failed, now):
    if nodes.keys() != POOL or info.keys() != POOL or not failed <= POOL:
        raise ValueError("Partition roster mismatch")
    result, gaps, reasons = {}, [], Counter()
    for name in sorted(nodes):
        node = nodes[name]
        if node["State"] not in ("ALLOCATED+CLOUD", "IDLE+CLOUD"):
            reasons["not ready"] += 1
            continue
        try:
            boot, daemon = [datetime.fromisoformat(node[k]) for k in ("BootTime", "SlurmdStartTime")]
        except (ValueError, KeyError):
            reasons["unconfirmed boot"] += 1
            continue
        if not boot <= daemon <= now or node["Partitions"] != PART or node["Gres"] != "gpu:a100:1":
            reasons["wrong node or clock"] += 1
            continue
        if node["State"] == "IDLE+CLOUD" and info[name] == "idle" and name not in running:
            status = "idle"
        elif node["State"] == "ALLOCATED+CLOUD" and info[name] == "alloc" and name in running:
            start, end = map(datetime.fromisoformat, running[name])
            gaps.append(int((start - daemon).total_seconds()))
            if daemon > start or (now - start).total_seconds() < 180 or end <= now:
                reasons["unstable or short observation"] += 1
                continue
            status = end.isoformat()
        else:
            reasons["inconsistent snapshots"] += 1
            continue
        if name in failed:
            reasons["previous unsuccessful allocation"] += 1
        else:
            result[name] = status
    return result, gaps, reasons


def snapshot():
    now = datetime.utcnow()
    info = dict(row.split("|") for row in slurm("sinfo", "-N", "-h", "-p", PART, "-o", "%N|%t"))
    nodes = {}
    for line in slurm("scontrol", "-o", "show", "node", "b-19-[1-400]"):
        fields = dict(pair.split("=", 1) for pair in line.split() if "=" in pair)
        nodes[fields["NodeName"]] = {k: fields.get(k, "") for k in
                                    ("State", "BootTime", "SlurmdStartTime", "Partitions", "Gres")}
    running = {}
    for row in slurm("squeue", "-p", PART, "-h", "-t", "R", "-o", "%N|%T|%S|%e|%D|%b"):
        name, state, start, end, count, gres = row.split("|")
        if state == "RUNNING" and count == "1" and gres in ("gres/gpu:1", "gres/gpu:a100:1"):
            if name in running:
                raise ValueError("Multiple jobs on an exclusive node")
            running[name] = [start, end]
    failed = set()
    for row in slurm("sacct", "-DX", "-nP", "-u", os.environ["USER"], "-A", ACCOUNT,
                     "-S", "2026-08-01", "-o", "Partition,State,NodeList"):
        part, state, name = row.split("|")
        if part == PART and state != "COMPLETED" and name != "None assigned":
            failed.add(name)
    candidates, gaps, reasons = choose(nodes, info, running, failed, now)
    if not candidates or len(candidates) == len(POOL) or "b-19-85" not in failed:
        raise ValueError("No safe candidate scope or incomplete history")
    excluded = POOL - candidates.keys()
    exclude = hostlist(excluded)
    if set(slurm("scontrol", "show", "hostnames", exclude)) != excluded:
        raise ValueError("Hostlist did not round-trip")
    return {"utc": now.isoformat(), "states": dict(Counter(info.values())),
            "exclude": exclude, "candidates": candidates, "rejected": dict(reasons),
            "known_unsuccessful": hostlist(failed), "daemon_to_job_start_seconds": sorted(gaps)}


if __name__ == "__main__":
    evidence = snapshot()
    with Path(sys.argv[1]).open("x", encoding="utf-8") as out:
        json.dump(evidence, out, indent=2)
    print(evidence["utc"], evidence["states"], evidence["rejected"])
    print(len(evidence["candidates"]), "candidates", sorted(evidence["candidates"].items(),
                                                          key=lambda row: row[1])[:5])
    print("Daemon to job start in seconds", evidence["daemon_to_job_start_seconds"])
    print("Excluded", evidence["exclude"])
