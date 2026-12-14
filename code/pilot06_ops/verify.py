"""Stream the final, private tar on the receiving host. Never deserialize a weight."""

from hashlib import sha256
import re
from pathlib import PurePosixPath
import subprocess
import sys
import tarfile
import time

from .bundle import record
from .budget import design
from .receipts import check_selection, read


def check(ok, message):
    if not ok:
        raise ValueError(message)


def stream(path, dest, deadline):
    dest.mkdir()
    hashes = {}
    with tarfile.open(path, "r:gz") as tf:
        for m in tf:
            name = m.name
            parts = PurePosixPath(name).parts
            check(
                m.isfile()
                and parts
                and name not in hashes
                and all(
                    re.fullmatch(r"[A-Za-z0-9_.-]+", x)
                    and x not in (".", "..")
                    and not x.endswith(".")
                    for x in parts
                ),
                "invalid or duplicate member",
            )
            target = dest.joinpath(*parts)
            check(target.resolve().is_relative_to(dest.resolve()), "archive escape")
            # Unpack only data consumed by the CPU analyst. Hash the complete stream.
            sink = None
            h = sha256()
            count = 0
            if target.suffix in (
                ".json",
                ".jsonl",
                ".log",
                ".csv",
                ".txt",
            ) and target.name not in ("tokenizer.json", "vocab.json", "merges.txt"):
                target.parent.mkdir(exist_ok=True, parents=True)
                sink = target.open("xb")
            try:
                with tf.extractfile(m) as src:
                    for block in iter(lambda: src.read(2**20), b""):
                        if time.time() >= deadline:
                            raise TimeoutError("local receipt window expired")
                        h.update(block)
                        count += len(block)
                        if sink:
                            sink.write(block)
            finally:
                if sink:
                    sink.close()
            check(count == m.size, "incomplete member")
            hashes[name] = h.hexdigest()
    return hashes


def inventory(dest, hashes, prefix):
    meta = read(dest / prefix / "terminal.json")
    check(
        meta["status"] == "complete" and meta["returncode"] == 0,
        "incomplete terminal record",
    )
    for dirname, mapping in (
        (prefix, meta["files"]),
        ("evidence/" + prefix, meta["evidence"]),
    ):
        check(mapping, "empty inventory")
        actual = {
            k[len(dirname) + 1 :]: v
            for k, v in hashes.items()
            if k.startswith(dirname + "/") and k != prefix + "/terminal.json"
        }
        check(actual == mapping, "archive content disagrees with terminal inventory")
    return meta["files"]


def training(dest, hashes, prefix, steps):
    files = inventory(dest, hashes, prefix)
    expected = {f"checkpoint-{n}" for n in range(8, steps + 1, 8)}
    check(
        {k.split("/")[0] for k in files if k.startswith("checkpoint-")} == expected,
        "missing or unexpected checkpoints",
    )
    for directory in expected:
        for name in (
            "checkpoint.json",
            "adapter_config.json",
            "adapter_model.safetensors",
            "optimizer.pt",
            "trainer_state.json",
            "rng_state.pth",
            "scheduler.pt",
            "cascade_rollout.pt",
        ):
            check(directory + "/" + name in files, "missing checkpoint payload")


def verify_full(ledger, receipt, analysis, result, completed, costs, deadline):
    check(receipt["weights"] is True, "full export required")
    dest = ledger / ("verified-" + receipt["name"].split(".")[0])
    hashes = stream(ledger / receipt["name"], dest, deadline)
    for name in ("S1", "I1-k1-s1", "I1-k4-s1"):
        training(dest, hashes, "smoke/" + name, 8)
    inventory(dest, hashes, "smoke/eval")
    check("inputs.json" in hashes, "inputs absent")
    scientific = "timing_only"
    if (dest / "runs/S1").exists():
        plan = read(dest / "protocol.json")
        steps = check_selection(ledger, plan)
        check(completed == design(plan["pairs"])[: len(completed)], "order mismatch")
        training(dest, hashes, "runs/S1", 96)
        for name in ("bank", "eval/base/000", "eval/S1/000"):
            inventory(dest, hashes, name)
        merged = inventory(dest, hashes, "merged")
        check(any(k.endswith(".safetensors") for k in merged), "missing merged weights")
        if (dest / "probe").exists():
            inventory(dest, hashes, "probe")
        check(
            {p.name for p in (dest / "runs").iterdir()}
            == {"S1"} | {f"I1-k{k}-s{s}" for k, s in completed},
            "unfinished arm needs recovery",
        )
        for k, s in completed:
            label = f"I1-k{k}-s{s}"
            training(dest, hashes, "runs/" + label, 144)
            for step in steps[1:]:
                inventory(dest, hashes, f"eval/{label}/{step:03d}")
        cost_path = ledger / "final-costs.json"
        path = ledger / "final-analysis.json"
        record(cost_path, costs)
        args = [
            sys.executable,
            "-B",
            "-m",
            "pilot06_analysis",
            "--root",
            str(dest),
            "--output",
            str(path),
            "--costs",
            str(cost_path),
        ]
        if not completed:
            args.append("--gate")
        left = deadline - time.time()
        if left <= 0:
            raise TimeoutError("no time to verify final release")
        status = subprocess.run(args, cwd=analysis, timeout=min(600, left)).returncode
        report = read(path)
        scientific = report["status"]
        check(
            report["synthetic"] is False
            and report["protocol_id"] == plan["protocol_id"],
            "different local protocol",
        )
        if result == "s1_gain_below_28":
            check(
                status == 1
                and report["passed"] is False
                and scientific == "gate_failed",
                "gate changed",
            )
        elif not completed:
            check(
                status == 0 and report["passed"] is True and scientific == "complete",
                "invalid gate",
            )
        elif result == "complete":
            check(
                status == 0
                and scientific == "complete"
                and report["effects"]
                and report["completed_pairs"] == plan["seeds"],
                "invalid full analysis",
            )
        else:
            expected = {
                f"I1-k{k}-s{s}" for k, s in design(plan["pairs"])[len(completed) :]
            }
            check(
                status == 2
                and scientific == "diagnostic"
                and {x["component"] for x in report["issues"]} == expected
                and all(
                    x["reason"] == "not started in this export"
                    for x in report["issues"]
                )
                and report["completed_pairs"] == plan["seeds"][: len(completed) // 2],
                "partial evidence mismatch",
            )
    else:
        check(
            result in ("minimum_exceeds_17", "budget_before_s1", "timing_only")
            and not (dest / "eval").exists(),
            "formal results missing or interrupted",
        )
    return dict(
        receipt, files_verified=len(hashes), analysis=scientific, release_verified=True
    )
