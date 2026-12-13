"""Offline e401-test02 interchange. Mutate disposable SYNTHETIC copies only."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory

from .continuity import digest, single_process
from .inputs import document, require
from .ledger import SYNTHETIC_REGISTER, scan, verify_synthetic
from .s1 import file_hash

WRITER = "832dd3f904ebe845861049758bddb5e9f89ca747"


def rebuild(base, original=None):
    """Read exact local Git objects. Only the portable CPU example runs."""
    src = base / "producer"
    for name in (
        "cascade/provenance.py",
        "cascade/continuity.py",
        "cascade/qwen3.json",
        "cascade/math_pool.py",
        "cascade/s1_source.py",
        "hpc/continuity_example.py",
        "hpc/summarize.py",
    ):
        out = src / name
        out.parent.mkdir(exist_ok=True, parents=True)
        out.write_bytes(
            subprocess.check_output(["git", "cat-file", "blob", f"{WRITER}:{name}"])
        )
    for package in ("cascade", "hpc"):
        (src / package / "__init__.py").touch()
    (src / "exercise.py").write_text(
        """from hpc.continuity_example import example
from cascade import continuity as c
from pathlib import Path

base=Path("..")
pin,pairs=example(base/"pilot")
for folder,run in pairs:
    original=(run/"events.jsonl").read_bytes()
    execution=(run/"execution.json").read_bytes()
    for bad in (original.replace(b'"resume":null',b'"resume":"checkpoint-8"'),
                original.splitlines(keepends=True)[0]+original,original+original):
        (run/"events.jsonl").write_bytes(bad)
        (run/"execution.json").write_bytes(bad.splitlines(keepends=True)[-1])
        try:
            c.successful_record(folder,run)
        except ValueError as exc:
            if "resume, restart or unclean exit" not in str(exc):
                raise
        else:
            raise AssertionError("writer accepted a second launch or resume")
        finally:
            (run/"events.jsonl").write_bytes(original)
            (run/"execution.json").write_bytes(execution)
for stage,ks,seed in (("I1",(4,),5),("R",(8,),1),("I2",(8,),2),("G0",(8,),42)):
    example(base/stage,stage,ks,seed,16 if stage=="G0" else 144)
""",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, "-B", "exercise.py"],
        cwd=src,
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=""),
    )
    pilot = base / "pilot"
    if original:

        def inventory(root):
            return {
                f.relative_to(root): file_hash(f)
                for f in root.rglob("*")
                if f.is_file()
            }

        require(
            inventory(pilot) == inventory(original),
            "rebuilt exchange differs from original bytes",
        )
    return pilot


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


@contextmanager
def changed(path, replacement):
    before = path.read_bytes()
    require(before != replacement, "ineffective SYNTHETIC mutation")
    path.write_bytes(replacement)
    try:
        yield
    finally:
        path.write_bytes(before)


@contextmanager
def self_signed(root):
    """Adversarial test only. Neither new digest is allowed to replace the pin."""
    register = document(root / "register.json")
    for item in register["attempts"]:
        folder = root / "external" / item["cell_id"] / f"{item['ordinal']:06d}"
        item["files"] = {p.name: file_hash(p) for p in folder.iterdir()}
    with changed(root / "register.json", encode(register)):
        yield digest(register)


def check(path):
    # Pin and verify all original files before making an isolated working copy.
    report = verify_synthetic(path)
    problems = {}

    def rejected(label, check):
        try:
            check()
        except ValueError as exc:
            problems[label] = str(exc)
            return
        raise AssertionError("SYNTHETIC challenge accepted: " + label)

    rejected("formal promotion", lambda: scan(path, SYNTHETIC_REGISTER, pilot=True))
    with TemporaryDirectory(prefix="SYNTHETIC-negative-") as temp:
        root = copytree(path, Path(temp) / "fixture")
        verify_synthetic(root)

        def replay():
            verify_synthetic(root)

        run = root / "runs" / "SYNTHETIC-0"
        other = root / "runs" / "SYNTHETIC-1"
        reg = document(root / "register.json")
        base = root / "external" / document(run / "run.json")["cell_id"]
        first, second = base / "000001", base / "000002"
        events = run / "events.jsonl"
        launch, done = map(json.loads, events.read_bytes().splitlines())
        for name, history in (
            (
                "mid-run resume",
                [dict(r, resume="checkpoint-8") for r in (launch, done)],
            ),
            ("second launch", [launch, launch, done]),
            ("second paired launch", [launch, done, launch, done]),
        ):
            with (
                changed(events, b"".join(map(encode, history))),
                changed_execution(run, history[-1]),
            ):
                rejected(name, lambda: single_process(run))
                rejected("register " + name, replay)
        for filename in ("metrics.jsonl", "reward_samples.jsonl"):
            original = (run / filename).read_bytes().splitlines(keepends=True)
            foreign = (other / filename).read_bytes().splitlines(keepends=True)
            t = len(original) // 2
            splice = dict(json.loads(original[t]))
            if filename == "metrics.jsonl":
                splice["grad_norm"] = 0.75
            else:
                splice["completion"] = "synthetic-b"
            for label, line in (
                ("swap", foreign[t]),
                ("rewrite", encode(splice)),
                ("drop", b""),
                ("duplicate", original[t] * 2),
                ("line ending", original[t].rstrip(b"\r\n") + b"\r\n"),
            ):
                with changed(
                    run / filename, b"".join(original[:t] + [line] + original[t + 1 :])
                ):
                    rejected(filename + " " + label, replay)
        with changed(run / "checkpoint-8" / "optimizer.pt", b"SYNTHETIC replacement"):
            rejected("foreign checkpoint", replay)
        for label, filename, data in (
            ("technical review omitted", first / "review.json", b"{}\n"),
            ("failure evidence omitted", first / "review-evidence", b""),
            (
                "wrong card",
                second / "process.json",
                encode(dict(document(second / "process.json"), device="1")),
            ),
            (
                "early batch",
                second / "terminal.sacct",
                (second / "terminal.sacct").read_bytes()
                + b"91002.batch||COMPLETED|0:0|2024-01-01T00:00:25|2024-01-01T00:00:29\n",
            ),
            ("replacement link", second / "step-024.json", b"{}\n"),
            ("restarted cursor", second / "start.json", b"{}\n"),
        ):
            with changed(filename, data):
                rejected(label, replay)
                with self_signed(root):
                    rejected("self-signed " + label, replay)
        for label, items in (
            ("prefix deleted", reg["attempts"][:1] + reg["attempts"][2:]),
            ("suffix deleted", reg["attempts"][:-1]),
            ("reordered", reg["attempts"][::-1]),
        ):
            with changed(
                root / "register.json",
                encode(dict(reg, count=len(items), attempts=items)),
            ):
                rejected(label, replay)
        require(
            verify_synthetic(root) == report, "SYNTHETIC copy changed after challenges"
        )
    return dict(**report, rejected=problems)


@contextmanager
def changed_execution(run, event):
    path = run / "execution.json"
    if event != document(path):
        with changed(path, encode(event)):
            yield
    else:
        yield


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", nargs="?", type=Path)
    args = parser.parse_args()
    if args.fixture:
        verify_synthetic(args.fixture)
    with TemporaryDirectory(prefix="SYNTHETIC-e401-") as tmp:
        pilot = rebuild(Path(tmp), args.fixture)
        result = check(pilot)
        result.update(
            writer=WRITER, exact_original_bytes=True if args.fixture else None
        )
        print(json.dumps(result, indent=2))
