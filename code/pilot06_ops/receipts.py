"""Check the copy received locally before advancing to another training run."""

import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import PurePosixPath

from .budget import PILOT, scheduled_steps
from .bundle import digest


def unpack(source, dest):
    # Only evidence files, from a dedicated new directory. No links or paths from the remote shell.
    dest.mkdir(exist_ok=False)
    with tarfile.open(source, "r:gz") as tf:
        for m in tf:
            parts = PurePosixPath(m.name).parts
            if (
                not m.isfile()
                or not parts
                or any(
                    not re.fullmatch(r"[a-zA-Z0-9._-]+", x)
                    or x in (".", "..")
                    or x.endswith(".")
                    for x in parts
                )
                or not m.name.endswith((".json", ".jsonl", ".log", ".csv", ".txt"))
            ):
                raise ValueError("unexpected evidence archive member")
            output = dest.joinpath(*parts)
            if not output.resolve().is_relative_to(dest.resolve()):
                raise ValueError("path outside private destination")
            output.parent.mkdir(exist_ok=True, parents=True)
            with tf.extractfile(m) as src, output.open("xb") as target:
                shutil.copyfileobj(src, target)


def gate(data):
    for key in ("base_correct", "s1_correct", "gain_count", "required_gain", "n"):
        if type(data[key]) is not int:
            raise ValueError("invalid gate count")
    a, b = data["base_correct"], data["s1_correct"]
    if not (
        data["required_gain"] == 28
        and data["n"] == 541
        and 0 <= a <= 541
        and 0 <= b <= 541
        and b - a == data["gain_count"]
        and data["passed"] is (b - a >= 28)
    ):
        raise ValueError("inconsistent S1 gate")
    return data["passed"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_selection(local, plan):
    steps = scheduled_steps(plan)
    design = read(local / "design.json")
    if (
        design["pairs"] != plan["pairs"]
        or design["eval_steps"] != list(steps)
        or design["schedule"] != plan.get("schedule", "full")
        or read(local / "freeze.json")["protocol_id"] != plan["protocol_id"]
    ):
        raise ValueError("archived protocol differs from frozen local selection")
    return steps


def inspect_copy(archive, local, analysis, label, costs, final):
    src = local / archive["name"]
    if digest(src) != archive["sha256"]:
        raise ValueError("local copy changed")
    dest = local / ("received-" + label)
    unpack(src, dest)
    term = read(dest / "runs" / label / "terminal.json")
    plan = read(dest / "protocol.json")
    check_selection(local, plan)
    if (
        term["protocol_id"] != plan["protocol_id"]
        or term["status"] != "complete"
        or term["returncode"] != 0
    ):
        raise ValueError("invalid terminal evidence")
    attempt = term["attempt_id"]
    if attempt in costs["by_attempt"]:
        raise ValueError("duplicate training attempt")
    price = local / ("costs-" + label + ".json")
    report = local / ("analysis-" + label + ".json")

    def analyze():
        args = [
            sys.executable,
            "-B",
            "-m",
            "pilot06_analysis",
            "--root",
            str(dest),
            "--costs",
            str(price),
            "--output",
            str(report),
        ]
        if label == "S1":
            args.append("--gate")
        status = subprocess.run(args, cwd=analysis, timeout=300).returncode
        r = read(report)
        run = r["runs"][label]
        if (
            r["pilot"] != PILOT
            or r["synthetic"] is not False
            or r["protocol_id"] != plan["protocol_id"]
        ):
            raise ValueError("unmatched analysis")
        if label == "S1":
            approved = gate(read(dest / "eval/S1/000/gate.json"))
            if (
                r["kind"] != "EXPERIMENT"
                or r["passed"] is not approved
                or gate(r) is not approved
                or status != (0 if approved else 1)
            ):
                raise ValueError("independent S1 check disagreed")
        else:
            # During the campaign the sole permitted issues are absent future cells.
            if run.get("complete") is not True or r["gate"]["passed"] is not True:
                raise ValueError("current arm not independently verified")
            if final:
                if status != 0 or r["status"] != "complete" or not r.get("effects"):
                    raise ValueError("paired analysis incomplete")
            else:
                expected = {f"I1-k{k}-s{s}" for s in plan["seeds"] for k in plan["ks"]}
                missing = expected - {p.name for p in (dest / "runs").iterdir()}
                if (
                    status != 2
                    or not missing
                    or not r["issues"]
                    or {e["component"] for e in r["issues"]} != missing
                    or any(
                        e["reason"] != "not started in this export" for e in r["issues"]
                    )
                ):
                    raise ValueError("unexpected partial result")
        point = run["evaluations"][-1]
        if point["step"] != (0 if label == "S1" else 144):
            raise ValueError("expected complete endpoint")
        return dict(
            attempt_id=attempt,
            seconds_per_step=run["seconds_per_step"],
            mixed_groups=run["mixed_groups"],
            ifeval=point["correct"]["ifeval"],
            math500=point["correct"]["math500"],
            passed=r["gate"]["passed"],
            paired_status=r["status"],
        )

    return attempt, price, analyze
