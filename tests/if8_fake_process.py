"""Isolated local subprocess, synthetic rows only. No trainer or device imports."""
import os
import runpy
import sys
import time
from pathlib import Path


def main():
    code = Path(__file__).resolve().parents[1]
    sys.path.insert(0, sys.argv[1])  # the harness' local pytest installation
    sys.path.insert(0, str(code))
    from hpc.if8_window.guard import Store
    from hpc.if8_window.runtime import Frame, FixtureIO, inside
    from hpc.if8_window.policy import Job, Window, require
    from hpc.if8_window.watch import Watch

    root = Path.cwd()
    store = Store(root)
    meta = store.read("synthetic")
    mode = meta["mode"]
    require(mode in {"healthy","interrupt","die","startup","writing","gap","query"}, "Bad fixture")
    w = Window(Job(**meta["cpu"]), meta["created"], meta["report"]["tar_sha256"])
    job = Job(**meta["gpu"])
    require(job.user == "alice" and job.jid == "101" and w.cpu.jid == "100", "Only test jobs")
    os.environ["SLURM_JOB_ID"] = job.jid
    host = Watch(w, job, store, lambda: meta["base"] + time.monotonic() - meta["epoch"])
    template = runpy.run_path(str(code / "tests/test_if8_window.py"))["LocalPayload"]

    def started():
        store.put("in-training", {"pid": os.getpid()})

    def stall():
        started()
        until = time.monotonic() + 20
        while not (root / "stop-fixture").exists() and time.monotonic() < until:
            time.sleep(.03)
        raise SystemExit(24)

    class SlowFixture(template):
        def training(self, args):
            if mode == "startup":
                stall()
            for sample in super().training(args):
                yield sample
                if sample.completed == 1 and mode != "writing":
                    if mode == "interrupt":
                        stall()
                    started()
                    if mode == "die":
                        raise SystemExit(23)
                    if mode == "gap":
                        time.sleep(5.1)
                if mode == "healthy":
                    time.sleep(.8)

    out = root / "out"
    io = FixtureIO([Frame("31000\n") for _ in range(8)])
    backend = SlowFixture(code, out)
    if mode == "writing":
        seal = backend.batch.seal
        def late(*args):
            seal(*args)
            stall()
        backend.batch.seal = late
    if mode == "query":
        def slow_query():
            started()
            time.sleep(5.3)
            return Frame("31000")
        io.device = slow_query
    try:
        inside(host, backend, io, code, meta["report"], out)
    except (ValueError,TimeoutError) as exc:
        store.put("failure", {"reason":str(exc), "closed":io.stopped})
        raise SystemExit(25)


if __name__ == "__main__":
    main()
