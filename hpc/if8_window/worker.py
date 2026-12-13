"""IF8 process lifecycle source. No entry point, submission command or credential."""
import json
import os
import socket
import subprocess
import time
from dataclasses import asdict

from . import bridge, inventory, native, payload, runtime, telemetry
from .guard import Clock, Store, binding_id, bounded, digest, interrupted
from .package import verify_tree
from .policy import Job, require
from .watch import Watch, reconcile

PERIOD = 1_000_000_000


def _sample():
    # Reserve 0.5 s to reap a timed-out command plus 0.1 s for handoff.
    raw, elapsed = native.capture(runtime.DEVICE, runtime.DEVICE_TIMEOUT - 0.6)
    return runtime.mib(runtime.Frame(raw, elapsed))


def _end_direct(proc):
    # No killpg in the container. The separate outer supervisor owns all descendants.
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=0.5)


class Worker:
    simulated = False

    def __init__(self, host, batch, publisher):
        self.host, self.batch, self.publisher = host, batch, publisher
        self.trace = self.model = None
        self.started = False
        self.sequence = 0

    def gate(self):
        # CPU and outer GPU supervisor retain their own clocks throughout.
        h = self.host
        monitor = Watch(h.w, h.job, h.store, h.now)
        monitor.seq = self.sequence
        monitor.inspect()
        self.sequence = monitor.seq

    def enter(self, stage):
        self.gate()
        if stage != "sealed":
            self.publisher.publish(stage)
            self.gate()

    def container(self):
        self.gate()
        require(os.environ.get("VLLM_USE_V1") == "0", "Unexpected vLLM runtime")

    def probe(self):
        self.gate()
        proc = native._spawn(runtime.PROBE)
        try:
            while proc.poll() is None:
                self.gate()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    continue
            require(proc.returncode == 0, "CUDA probe failed")
            self.gate()
        finally:
            _end_direct(proc)

    def training(self, args):
        require(not self.started and args == self.batch.command(self.trace.out, self.model)
                and args[:5] == ["torchrun", "--standalone", "--nproc_per_node=1", "-m",
                                 "cascade.train"], "Duplicate or unexpected worker")
        self.started = True
        self.gate()
        start = last = time.perf_counter_ns()
        proc = native._spawn(tuple(args))
        seq, due = 0, start
        try:
            while True:
                self.gate()
                status = proc.poll()
                if status is None:
                    delay = (due - time.perf_counter_ns()) / PERIOD
                    if delay > 0:
                        try:
                            proc.wait(timeout=delay)
                        except subprocess.TimeoutExpired:
                            pass
                        continue
                else:
                    require(status == 0, "Nonzero training exit")
                # Also observe after a clean exit, even between two scheduled ticks.
                before = time.perf_counter_ns()
                require(before - last < telemetry.GAP_NS, "Sampling stalled")
                value = bounded(_sample, timeout=runtime.DEVICE_TIMEOUT)
                stamp = time.perf_counter_ns()
                require(stamp - before < PERIOD * runtime.DEVICE_TIMEOUT and
                        0 < stamp - last <= telemetry.GAP_NS, "Late reading")
                self.gate()
                seq += 1
                yield telemetry.Observation(seq, stamp, value)
                last = stamp
                if status is not None:
                    return
                # Fixed monotonic grid. Skip missed slots, never invent backfill.
                due = start + ((time.perf_counter_ns() - start) // PERIOD + 1) * PERIOD
        finally:
            _end_direct(proc)

    def finish(self, code, report, out):
        try:
            result = payload._drive(self, self.host, code, report, out)
            self.gate()
            self.publisher.publish("sealed", result)
            self.gate()
            return result
        except BaseException:
            if self.trace is not None:
                (out / "draft.json").unlink(missing_ok=True)
            raise


def _match_job(job):
    env = os.environ
    require(env["SLURM_JOB_ID"] == job.jid and env["SLURM_JOB_PARTITION"] == job.partition
            and env["SLURM_JOB_ACCOUNT"] == job.account
            and int(env.get("SLURM_RESTART_COUNT", "0")) == job.restart, "Wrong task environment")


def _inside(fd):
    native.denied()
    from hpc import if8_batch
    with interrupted(), socket.socket(fileno=fd) as channel:
        inv, window = inventory.site_inputs()
        inv.check_container(window)
        layout = inv.layout
        channel.settimeout(5)
        hello = json.loads(channel.recv(65536))
        job = Job(**hello["job"])
        _match_job(job)
        store = Store(layout.scratch)
        host = Watch(window, job, store, Clock())
        require(hello["key"] == host.key and store.read("batch")["key"] == host.key,
                "Missing host claim")
        host.inspect()
        out = layout.scratch / "runs" / ("g0-if8-" + job.jid)
        worker = Worker(host, if8_batch, bridge.BoundPublisher(store, host.key, channel))
        worker.finish(layout.code, hello["report"], out)


def _outside(host, report):
    native.denied()
    inv, window = inventory.site_inputs()
    layout = inv.layout
    require(window == host.w and host.store.root == Store(layout.scratch).root and
            report["tar_sha256"] == inv.archive, "Changed package, guard or namespace")
    _match_job(host.job)
    bounded(inv.check_host, window)
    bounded(verify_tree, layout.code, report)
    child = bridge.Container(host, layout, dict(job=asdict(host.job), key=host.key, report=report))
    try:
        host.supervise(child, child.wait)
    finally:
        child.close()


def reconcile_native(store, window, cpu, gpu, allocations, out):
    verdict = reconcile(store, window, cpu, gpu, allocations, out)
    candidate = bounded(store.record, "candidate")
    require(digest(candidate) == verdict["candidate"], "Candidate changed during reconciliation")
    bounded(bridge.verify_chain, store, binding_id(window, gpu.identity()), candidate)
    return verdict


if __name__ == "__main__":
    raise SystemExit("DENIED: no worker launch")
