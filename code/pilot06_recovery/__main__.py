"""Only works on a previously verified, frozen campaign. Never launches training."""

import json
import os
import sys
import subprocess
import time
from pathlib import Path
from cascade import continuity as c
from cascade.provenance import file_sha256
from pilot06 import workflow as w, scoring
from pilot06.inputs import ROOT, files, offline, require
from pilot06.__main__ import parse
from . import FAILED, PINS, PROTOCOL, SOURCE, WEIGHTS
from .reference import receipt


def attest(root, info):
    for name, sha in PINS.items():
        require(file_sha256(root / name) == sha, "changed original " + name)
    require(w.protocol(root, info)["protocol_id"] == PROTOCOL, "changed protocol")
    for prefix in ("runs/S1", "merged", "eval/base/000"):
        w.complete(root / prefix, PROTOCOL)
    m = w.source(root, PROTOCOL)
    require(
        m["s1_source_id"] == SOURCE
        and m["model_sha256"]["model.safetensors"] == WEIGHTS,
        "wrong S1",
    )
    require(
        not (root / "eval/S1").exists()
        and not (root / "probe").exists()
        and set(x.name for x in (root / "runs").iterdir()) == {"S1"},
        "later work exists",
    )
    old = root / "bank"
    t = c.read(old / "terminal.json")
    require(
        file_sha256(old / "terminal.json") == FAILED
        and t["status"] == "unresolved"
        and t["returncode"] == 1
        and t["s1_source_id"] == SOURCE,
        "not the observed failure",
    )
    actual = files(old)
    actual.pop("terminal.json")
    require(
        actual == t["files"] and files(root / "evidence/bank") == t["evidence"],
        "changed partial bank",
    )
    return receipt()


def quarantine(root):
    old = root.parent / "e532-failed"
    require(not old.exists() and not old.is_symlink(), "quarantine exists")
    old.mkdir(mode=0o700)
    for name in ("bank", "evidence/bank"):
        src = root / name
        target = old / name
        target.parent.mkdir(exist_ok=True)
        require(src.resolve() == src and not target.exists(), "bad quarantine path")
        src.rename(target)
    c.publish(root / "evidence/e532.json", receipt())


def run_process(root, path, phase, plan_id, lock_fd):
    if phase == "panel":
        return w.run_process(root, path, phase, plan_id, lock_fd)
    require(phase in ("bank", "kl"), "no other e532 phase")
    log = path / f"{phase}.log"
    start = time.monotonic()
    with log.open("xb") as f:
        rc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-u",
                "-m",
                "pilot06_recovery.phase",
                str(root),
                str(path.relative_to(root)),
                phase,
                plan_id,
                str(lock_fd),
            ],
            pass_fds=(lock_fd,),
            cwd=ROOT,
            stdout=f,
            stderr=subprocess.STDOUT,
        ).returncode
    event = dict(
        phase=phase,
        returncode=rc,
        elapsed_seconds=time.monotonic() - start,
        ended_ns=time.time_ns(),
        log_sha256=file_sha256(log),
    )
    c.publish(path / f"{phase}.exit.json", event)
    print(json.dumps(event), flush=True)
    return rc


def dispatch(root, a, info, fd):
    path, b, phases = w.cell(root, a, info)
    require(
        phases in (["bank"], ["panel", "kl"])
        and b["protocol_id"] == PROTOCOL
        and b["s1_source_id"] == SOURCE,
        "unexpected operation",
    )
    path.mkdir(parents=True, exist_ok=False)
    evidence = root / "evidence" / path.relative_to(root)
    evidence.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    reg = dict(
        binding=b,
        phases=phases,
        attempt_id=b["attempt_id"],
        registered_ns=time.time_ns(),
        path=path.relative_to(root).as_posix(),
    )
    plan_id = c.publish(evidence / "registration.json", reg)
    rc, status = None, "unresolved"
    try:
        for phase in phases:
            rc = run_process(root, path, phase, plan_id, fd)
            require(rc == 0, "phase failed: " + phase)
        if a.action == "evaluate" and b["stage"] == "S1":
            proof = scoring.gate(
                c.read(root / "eval/base/000/summary.json"),
                c.read(path / "summary.json"),
            )
            c.publish(path / "gate.json", proof)
        status = "complete"
    finally:
        c.publish(
            path / "terminal.json",
            dict(
                b,
                registration_id=plan_id,
                status=status,
                returncode=rc,
                ended_ns=time.time_ns(),
                elapsed_seconds=time.monotonic() - start,
                evidence=files(evidence),
                files=files(path),
            ),
        )
    return dict(
        status=status,
        path=reg["path"],
        terminal_sha256=file_sha256(path / "terminal.json"),
    )


def main(args):
    import fcntl

    os.umask(0o077)
    require(len(args) >= 3 and args[0] == "--root", "missing root")
    root = Path(args[1]).resolve(strict=True)
    require(root == Path("/workspace/pilot-0.6B/results"), "wrong recovery root")
    with (root / ".pilot06.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline(root)
        info = w.check(root)
        if args[2:] == ["attest"]:
            return attest(root, info)
        if args[2:] == ["isolate"]:
            attest(root, info)
            quarantine(root)
            return receipt()
        require(
            c.read(root / "evidence/e532.json") == receipt(), "recovery source changed"
        )
        a = parse(args)
        require(a.action in ("bank", "evaluate"), "no training, merge or refreeze")
        return dispatch(root, a, info, lock.fileno())


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:]), sort_keys=True))
