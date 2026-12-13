"""Restricted process transport and self-only controller reads.

There is no submitting client or permission switch. The process boundary is
closed unconditionally, including direct calls. Tests replace *that syscall*
with a harmless local program, never a scheduler binary.
"""
import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path

from . import accounting, replay
from .collector import BASE, TIMEOUT, Collector, Read, Receipt
from .guard import identity_ok
from .policy import ACCOUNT, END_STATES, GPU, Refused, require


def denied():
    raise Refused("DENIED: source review only, no external execution")


def _spawn(argv, **options):
    denied()
    return subprocess.Popen(argv, shell=False, close_fds=True, stdin=subprocess.DEVNULL, **options)


def capture(argv, timeout):
    """Only called with fixed argv from the typed adapters. Include creation in timeout."""
    start = time.monotonic()
    env = dict(os.environ, TZ="UTC", LC_ALL="C")
    for key in list(env):
        if key.startswith(("SQUEUE_", "SLURM_TIME_FORMAT", "SACCT_", "SSHARE_")):
            del env[key]
    proc = _spawn(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    try:
        out, err = proc.communicate(timeout=max(0, timeout - (time.monotonic() - start)))
    except BaseException as exc:
        proc.kill()
        proc.communicate(timeout=0.5)
        if isinstance(exc, subprocess.TimeoutExpired):
            raise TimeoutError("Read deadline") from exc
        raise
    elapsed = time.monotonic() - start
    if elapsed >= timeout:
        raise TimeoutError("Late response")
    require(proc.returncode == 0 and not err and len(out) <= 8 << 20, "Failed or ambiguous response")
    return out.decode("utf-8", errors="strict"), elapsed


def _parallel(*reads):
    # No pool finalizer joining stuck readers during emergency shutdown.
    # Guard.tick independently bounds the full snapshot at 1 s.
    deadline = time.monotonic() + TIMEOUT
    results = queue.Queue()

    def run(index, fn):
        try:
            results.put((index, fn(), None))
        except BaseException as exc:
            results.put((index, None, exc))

    for index, fn in enumerate(reads):
        threading.Thread(target=run, args=(index, fn), daemon=True).start()
    values = [None] * len(reads)
    for _ in reads:
        try:
            i, value, error = results.get(timeout=max(0, deadline-time.monotonic()))
        except queue.Empty as exc:
            raise TimeoutError("Controller snapshot deadline") from exc
        if time.monotonic() >= deadline:
            raise TimeoutError("Late snapshot")
        if error:
            raise error
        values[i] = value
    return tuple(values)


QUEUE = ("squeue", "-h", "-p", GPU, "-t", "RUNNING", "-o", "%N|%S|%T|%P")
NODES = ("scontrol", "show", "nodes", "b-19-[1-400]", "-o")


def cold_starts(queue, controls, now):
    """Keep only machine/start metadata from the target partition. No job or user fields."""
    running = {}
    for line in queue.lines():
        node, start, phase, partition = line.split("|")
        if partition == GPU and phase == "RUNNING" and re.fullmatch(r"b-19-\d+", node):
            t = replay.utc(start)
            if 0 <= now-t <= 600:
                require(node not in running, "Ambiguous node")
                running[node] = t
    found = {}
    for line in controls.lines():
        pairs = re.findall(r"(?:^|\s)(NodeName|Gres|BootTime|SlurmdStartTime|State)=(\S*)", line)
        info = dict(pairs)
        node = info.get("NodeName")
        if node not in running:
            continue
        require(len(info) == len(pairs) == 5 and node not in found, "Uncertain node status")
        if (info["State"] not in ("ALLOCATED", "ALLOCATED+CLOUD") or
                info["Gres"] != "gpu:a100:1"):
            continue
        found[node] = (node, replay.utc(info["BootTime"]), replay.utc(info["SlurmdStartTime"]),
                       running[node], "RUNNING", GPU, info["Gres"])
    return tuple(found.values())


class NativeCollector(Collector):
    """No tape or fallback to synthetic accounting. Cannot satisfy Guard.prepare here."""
    simulated = False
    history_pair = staticmethod(_parallel)

    def __init__(self, window, store, root, portal=None):
        self.w, self.store, self.root = window, store, Path(root)
        self.owner, self.portal = window.cpu.user, portal
        self.binding = self.witness = None
        self.receipt_seen = False
        self.candidate_id = None
        self.cancelled = []
        require(re.fullmatch(r"[A-Za-z0-9_][\w.-]*", self.owner), "Invalid owner")

    def read(self, *args):
        me = self.owner
        acct = ("sacct", "-D", "-nP", "-u", me, "-A", ACCOUNT, "-S", BASE)
        safe = {QUEUE, NODES, ("squeue", "-h", "-u", me, "-o", "%i|%u|%a|%T"),
                ("sshare", "-u", me, "-A", ACCOUNT, "-Pn", "-o",
                 "Account,User,GrpTRESMins,GrpTRESRaw,TRESRunMins"),
                acct + ("--partition="+GPU, "-o", ",".join(accounting.COLUMNS.split(",")[:11])),
                acct + ("-X", "-j", "74986,75819", "-o", "JobID,State")}
        ids = [self.w.cpu.jid]
        if self.portal:
            ids.append(self.portal[0])
        if self.candidate_id:
            ids.append(self.candidate_id)
        if self.binding:
            ids.append(self.binding[0])
            safe.add(acct + ("-j", self.binding[0], "-o", accounting.COLUMNS))
        require(all(re.fullmatch("[1-9][0-9]*", i) for i in ids), "Bad job ID")
        safe.update(("scontrol", "show", "job", "-o", i) for i in ids)
        require(args in safe, "Unknown command or unrelated job")
        request = Read(args)
        raw, _ = capture(request.args, request.timeout)
        response = replay.Response(raw, request.tz)
        response.lines()
        return response

    def observe_receipt(self, response, cluster, submitted, now):
        """Parse an already captured receipt. Ambiguity consumes the only observation."""
        require(not self.receipt_seen and not self.binding, "Reconcile only")
        self.receipt_seen = True
        self.candidate_id = Receipt(cluster).parse(response)
        require(int(self.candidate_id) > int(self.w.cpu.jid), "Unrelated receipt")
        job = self.control(self.candidate_id)
        self.attach(job, submitted, now)
        return job

    def evidence(self, base):
        from dataclasses import replace
        jobs, nodes = _parallel(lambda: self.read(*QUEUE), lambda: self.read(*NODES))
        return super().evidence(replace(base, nodes=cold_starts(jobs, nodes, base.measured)))

    def snapshot(self, identity):
        require(identity and identity == self.binding, "Different attempt")
        # Read sacct concurrently even on the transition tick. Never reuse a prior snapshot.
        cpu, gpu, rows, claim = _parallel(lambda: self.control(self.w.cpu.jid),
                                         lambda: self.lookup(identity[0]), self.accounting,
                                         self.read_claim)
        return self.join(identity, cpu, gpu, lambda: rows, lambda: claim)

    def cancel_if_same(self, identity):
        require(identity and identity == self.binding and identity not in self.cancelled,
                "Unbound or duplicate withdrawal")
        current = self.lookup(identity[0])
        require(identity_ok(self.w, identity, current) and current.phase not in END_STATES,
                "Changed withdrawal identity")
        self.cancelled.append(identity)
        # No action client. A read plus a later scancel is not an atomic compare-and-cancel.
        denied()


if __name__ == "__main__":
    raise SystemExit("DENIED: no control interface")
