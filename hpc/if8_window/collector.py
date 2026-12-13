"""Interface contract with a read-only tape as the sole transport. No execution API."""
import re
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

from . import accounting, replay
from .guard import bounded, identity_ok
from .policy import ACCOUNT, GPU, END_STATES, records, require

BASE = "2026-12-11T23:00:00"
TIMEOUT = 0.8


@dataclass(frozen=True)
class Read:
    args: tuple
    timeout: float = TIMEOUT
    tz: str = "UTC"


class Tape:
    def __init__(self, frames):
        self.frames = deque(frames)
        self.reads = []

    def read(self, request):
        require(request.args[0] in ("squeue", "sacct", "sshare", "scontrol")
                and request.tz == "UTC" and request.timeout == TIMEOUT, "Only captured reads")
        self.reads.append(request)
        require(self.frames, "No captured response")
        expected, response, elapsed = self.frames.popleft()
        require(expected == request and type(response) is replay.Response, "Unmatched read")
        if not 0 <= elapsed < request.timeout:
            raise TimeoutError("Capture timed out")
        response.lines()
        return response


class Receipt:
    """Consume an already supplied response once, never submit or reconstruct a lost ID."""
    def __init__(self, cluster):
        self.cluster, self.consumed = cluster, False

    def parse(self, captured):
        require(not self.consumed, "Receipt consumed, reconcile only")
        self.consumed = True
        require(type(captured) is replay.Response and captured.status == 0 and captured.tz == "UTC",
                "Unknown outcome")
        match = re.fullmatch(r"([1-9][0-9]*)(?:;([a-zA-Z0-9_.-]+))?\n?", captured.text)
        require(match and match[2] in (None, self.cluster), "Ambiguous parsable ID, reconcile only")
        return match[1]


class Collector:
    """Guard dependency for replay. The only cancellation effect is a recorded intent."""
    simulated = True

    def __init__(self, window, store, root, tape, portal=None):
        require(type(tape) is Tape, "No live transports")
        self.w, self.store, self.root, self.tape = window, store, Path(root), tape
        self.owner, self.portal = window.cpu.user, portal
        self.binding, self.cancelled = None, []
        self.witness = None
        require(re.fullmatch(r"[\w.-]+", self.owner), "Invalid owner")

    def read(self, *args):
        return bounded(self.tape.read, Read(tuple(args)), timeout=TIMEOUT)

    def control(self, jid, original=0):
        require(jid.isdigit(), "Bad job ID")
        j = replay.job(self.read("scontrol", "show", "job", "-o", jid), original)
        require(j.jid == jid and j.user == self.owner and j.account == ACCOUNT, "Owner changed")
        return j

    def evidence(self, base):
        # No partition/account prefilter. Never hide a second job.
        self.witness = None
        raw = self.read("squeue", "-h", "-u", self.owner, "-o", "%i|%u|%a|%T")
        ids = replay.personal_queue(raw, self.owner)
        require(len(ids) in (1,2) and self.w.cpu.jid in ids and len(ids) == len(set(ids))
                and all(j == self.w.cpu.jid or (self.portal and j == self.portal[0]) for j in ids),
                "Unknown job in queue")
        jobs = tuple(self.control(j) for j in ids)
        share = self.read("sshare", "-u", self.owner, "-A", ACCOUNT, "-Pn", "-o",
                          "Account,User,GrpTRESMins,GrpTRESRaw,TRESRunMins")
        limit, raw_usage, outstanding = replay.share(share, self.owner)
        self.witness = replace(base, queue=ids, queue_raw=raw.text, queue_jobs=jobs, portal=self.portal,
                               limit=limit, raw=raw_usage, outstanding=outstanding)
        return self.witness

    def consume(self, evidence):
        expected, self.witness = self.witness, None
        require(expected is not None and expected == evidence and evidence.queue_raw,
                "Missing or modified collector snapshot")

    @staticmethod
    def history_pair(first, second):
        return first(), second()

    def prior_records(self):
        _, cpu, csv = records(self.root)
        args = ("sacct","-D","-nP","-u",self.owner,"-A",ACCOUNT,"-S",BASE)
        previous, guards = self.history_pair(
            lambda: self.read(*args, "--partition="+GPU, "-o", ",".join(accounting.COLUMNS.split(",")[:11])),
            lambda: self.read(*args, "-X", "-j", "74986,75819", "-o", "JobID,State"))
        accounting.decode(previous)
        states = [line.split("|") for line in guards.lines()]
        require(len(states) == 2 and {a:b.split(" by ")[0] for a,b in states} ==
                {k:cpu[k] for k in ("74986","75819")}, "Earlier guards changed")
        return previous.lines(), cpu, csv

    def attach(self, job, submitted, now):
        require(self.binding is None, "Already bound")
        self.binding = self.w.binding(job, submitted, now)

    def lookup(self, jid):
        require(self.binding and self.binding[0] == jid, "Unknown binding")
        return self.control(jid, self.binding[-1])

    def accounting(self):
        require(self.binding, "No binding")
        return self.read("sacct", "-D", "-nP", "-u", self.owner, "-A", ACCOUNT, "-S", BASE,
                         "-j", self.binding[0], "-o", accounting.COLUMNS)

    def snapshot(self, identity):
        require(identity == self.binding, "Different attempt")
        cpu = self.control(self.w.cpu.jid)
        gpu = self.lookup(identity[0])
        return self.join(identity, cpu, gpu, self.accounting, self.read_claim)

    def join(self, identity, cpu, gpu, read_accounting, read_claim):
        require(identity_ok(self.w, identity, gpu), "Changed GPU identity")
        if gpu.phase == "COMPLETED":
            capture = read_accounting()
            rows = accounting.completed(capture, identity)
            last = accounting.decode(capture, identity)[-1]
            require((gpu.start, gpu.end, gpu.restart, gpu.submit) ==
                    (last.start, last.end, last.restart, last.submit), "Terminal job mismatch")
            prior = rows[:-1]
        else:
            prior = accounting.earlier(read_accounting(), identity, gpu) if gpu.restart else []
        return cpu, gpu, prior, read_claim()

    def read_claim(self):
        try:
            return self.store.read("batch")
        except FileNotFoundError:
            self.store.active()
            return None

    def cancel_if_same(self, identity):
        require(identity == self.binding and identity not in self.cancelled, "Wrong cancellation")
        current = self.lookup(identity[0])
        require(identity_ok(self.w, identity, current) and current.phase not in END_STATES,
                "Cancellation identity changed")
        self.cancelled.append(identity)  # no dispatch, no CLI, no shell even in test mode


if __name__ == "__main__":
    raise SystemExit("DENIED: no live control transport")
