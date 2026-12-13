"""Host-side supervision and offline reconciliation. No cluster entry point."""
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from .guard import TTL, TICK, Attempt, Lease, binding_id, bounded, digest, identity_ok, interrupted
from .policy import ENTRY, HARD, RESERVE, SKEW, STOP_MARGIN, WALL, WORK, require
from .policy import TERM_GRACE, KILL_WAIT, STOP_TIMEOUT
from . import telemetry

# A single session leader must contain the container and all descendants, including torchrun.
# A stage is the child's progress report. The host remains outside the container.
STAGES = ("container", "cuda", "preflight", "training", "checkpoint", "sealed")
SYNC, SYNC_POLL = 4, 0.25
OUTPUTS = ("draft.json", "reward_samples.jsonl", "metrics.jsonl", "audit50.jsonl", "run.json",
           telemetry.LOG)
MEMBERS = ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json",
           "adapter_model.safetensors", "adapter_config.json", "checkpoint.json", "cascade_rollout.pt")


def verify_outputs(out, result, jid):
    require(set(result["hashes"]) == set(OUTPUTS), "Missing outputs")
    out = Path(out)
    def check(path, expected):
        require(path.is_file() and not path.is_symlink(), "Missing output")
        with path.open("rb") as f:
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        require(h.hexdigest() == expected, "Output changed")
    for name, expected in result["hashes"].items():
        check(out / name, expected)
    draft = json.loads((out / "draft.json").read_bytes())
    telemetry.replay(out, result["device"], draft)
    require(draft["job_id"] == jid and draft["steps"] == 8 and draft["distinct_samples"] == 512
            and draft["diagnostic_only"] is True and set(draft["verified_checkpoint"]) == set(MEMBERS),
            "Wrong draft")
    for name, expected in draft["verified_checkpoint"].items():
        check(out / "checkpoint-8" / name, expected)


class Group:
    """POSIX group handle for an injected local process. Never signal the supervisor group."""
    def __init__(self, leader):
        self.leader = leader
        self.pgid = leader.pid
        require(self.pgid > 1 and os.getpgid(leader.pid) == self.pgid != os.getpgrp(),
                "Require a private process group")

    def poll(self):
        return self.leader.poll()

    def stop(self):
        try:
            os.killpg(self.pgid, signal.SIGTERM)
            try:
                self.leader.wait(timeout=TERM_GRACE)
            except subprocess.TimeoutExpired:
                pass
            # A descendant could survive even when the leader already exited.
            os.killpg(self.pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.leader.wait(timeout=KILL_WAIT)


class Watch:
    """Called outside the container. No progress event extends the wall clock."""
    def __init__(self, window, gpu, store, now):
        self.w, self.job, self.store, self.now = window, gpu, store, now
        self.key = binding_id(window, gpu.identity())
        self.seq = 0
        self.last = self.cutoff = None
        self.finished = False
        self.phase = 0

    def inspect(self, *, entry=False, committing=False, syncing=False):
        t = self.now()
        if self.last is not None:
            require(0 <= t - self.last <= 5, "Missed lease check")

        def read():
            bound = self.store.read("bound")
            require(bound == dict(guard=self.w.cpu.jid, key=self.key, jid=self.job.jid), "Wrong binding")
            return Lease(**self.store.read("lease"))
        lease = bounded(read)
        checked = self.now()
        require(checked - t <= 1 and (self.last is None or checked - self.last <= 5),
                "Delayed lease check")
        configuring = syncing and entry and lease.phase == "CONFIGURING"
        require(lease.key == self.key and lease.jid == self.job.jid and lease.guard == self.w.cpu.jid
                and lease.restart == self.job.restart and lease.seq >= max(self.seq, 1)
                and (configuring or lease.phase == "RUNNING") and lease.deadline == self.w.t0 + HARD,
                "Changed lease identity or state")
        cutoff = min(self.w.t0 + WORK, self.job.end)
        require(self.w.t0 - SKEW <= lease.issued <= checked + SKEW and lease.expires == lease.issued + TTL
                and checked + SKEW < lease.expires
                and lease.cutoff == (self.w.t0 + WORK if configuring else cutoff)
                and self.job.start <= lease.issued + SKEW
                and checked + STOP_MARGIN < cutoff and checked + SKEW < lease.deadline
                and 0 <= lease.charge < RESERVE - WALL - (HARD - WORK) - STOP_MARGIN,
                "Expired lease, budget or deadline")
        require(not entry or checked + STOP_MARGIN < self.w.t0 + ENTRY, "Late GPU entry")
        require(not entry or 0 < lease.need < cutoff - checked - STOP_MARGIN, "Too little time")
        require(not committing or self.phase == len(STAGES) - 1, "Missing final verification")
        self.last, self.seq, self.cutoff, self.configuring = checked, lease.seq, cutoff, configuring
        return checked

    def claim(self, wait=time.sleep):
        require(not self.finished and self.last is None and self.job.phase == "RUNNING"
                and identity_ok(self.w, self.job.identity(), self.job), "Invalid or repeated entry")
        started = self.now()
        t = self.inspect(entry=True, syncing=True)
        admission = dict(key=self.key, restart=self.job.restart, at=t, seq=self.seq, start=started)
        bounded(self.store.put, "admission", admission)
        # Only the winner may revoke. A duplicate or misbound entry must not
        # invalidate the legitimate group or disturb its one-shot marker.
        try:
            # One claimant, one absolute deadline. No writes to lease or replay of entry.
            stop = started + SYNC
            for _ in range(int(SYNC / SYNC_POLL)):
                if not self.configuring:
                    break
                require(t < stop, "Heartbeat synchronization timeout")
                wait(min(SYNC_POLL, stop - t))
                t = self.inspect(entry=True, syncing=True)
            require(not self.configuring and t <= stop, "Heartbeat synchronization timeout")
            # SYNC bounds the first observed RUNNING pulse. Revalidate the lease
            # and unchanged entry/work cutoffs before and after writing the lock.
            first_running = self.seq
            self.inspect(entry=True)
            bounded(self.store.put, "batch", dict(key=self.key, restart=self.job.restart, at=t,
                    seq=first_running, admission=digest(admission)))
            self.inspect(entry=True)
        except BaseException:
            bounded(self.store.revoke)
            raise

    def supervise(self, child, wait=time.sleep):
        """child.start() starts one private group. child.progress() reads its journal.

        The outer supervisor owns no blocking CUDA, file verification or container operation.
        The injected child handle MUST accept stop() even while start() is outstanding.
        """
        result = None

        def drain():
            nonlocal result
            events = bounded(child.progress)
            for state, value in (events if isinstance(events, list) else [events]):
                require(STAGES[self.phase] == state or
                        (self.phase + 1 < len(STAGES) and STAGES[self.phase+1] == state),
                        "Unexpected stage")
                self.phase, result = STAGES.index(state), value

        with interrupted():
            self.claim(wait)
            try:
                bounded(child.start)
                while True:
                    self.inspect()
                    drain()
                    # Child progress is untrusted. Recheck after every potentially blocking read.
                    self.inspect()
                    code = bounded(child.poll)
                    if code is not None:
                        if code == 0 and STAGES[self.phase] != "sealed":
                            drain()  # seal could have raced the last progress read
                        require(code == 0 and STAGES[self.phase] == "sealed", "Child failed or incomplete")
                        self.commit(result)
                        return
                    wait(TICK)
            finally:
                if not self.finished:
                    try:
                        bounded(child.stop, timeout=STOP_TIMEOUT)
                    finally:
                        # Even a pending write that completes after our timeout
                        # cannot be countersigned by the guard after revocation.
                        bounded(self.store.revoke)

    def commit(self, result):
        self.inspect(committing=True)
        require(result["steps"] == 8 and result["samples"] == 512 and result["verified"] is True
                and set(result["hashes"]) == set(OUTPUTS)
                and result["package"] == self.w.package_sha, "Incomplete provisional result")
        bounded(self.store.put, "candidate", result)
        t = self.inspect(committing=True)
        bounded(self.store.put, "pending", dict(key=self.key, restart=self.job.restart,
                finished=t, seq=self.seq, candidate=digest(result),
                batch=digest(bounded(self.store.read, "batch"))))
        self.inspect(committing=True)
        self.finished = True


def reconcile(store, window, cpu, gpu, allocations, out):
    """Check after *both* terminal rows. Returns an offline verdict, never an admission credential."""
    require(cpu.identity() == window.cpu.identity() and cpu.start == window.t0
            and cpu.phase == gpu.phase == "COMPLETED" and cpu.restart == 0
            and identity_ok(window, gpu.identity(), gpu), "Both terminal identities required")
    def read(name):
        return bounded(store.record, name)
    terminal, pending, candidate = read("terminal"), read("pending"), read("candidate")
    # One assigned parent per restart (not .batch/.extern). Repeated identical
    # database records are counted once. Distinct DBIndex rows are never folded.
    rows = {}
    for row in allocations:
        require(row.db.isdigit() and type(row.seconds) is int and row.seconds > 0
                and rows.setdefault(row.restart, row) == row, "Invalid allocation")
    require(set(rows) == set(range(gpu.restart + 1)) and
            len({a.db for a in rows.values()}) == len(rows) and rows[gpu.restart].batch
            and rows[gpu.restart].seconds == gpu.end - gpu.start and
            [rows[i] for i in range(gpu.restart)] == [Attempt(**a) for a in terminal["attempts"]],
            "Missing terminal or changed accounting")
    actual = sum(a.seconds for a in rows.values())
    reserved = terminal["charge"] + rows[gpu.restart].seconds
    admission, batch, binding = read("admission"), read("batch"), read("bound")
    key = binding_id(window, gpu.identity())
    require(binding == dict(key=key, guard=cpu.jid, jid=gpu.jid)
            and all(r["key"] == key and r["restart"] == gpu.restart
                    for r in (terminal, pending, batch, admission))
            and batch["admission"] == digest(admission) and pending["batch"] == digest(batch)
            and terminal["pending"] == digest(pending) and pending["candidate"] == digest(candidate)
            and candidate["package"] == window.package_sha and candidate["verified"] is True
            and candidate["steps"] == 8 and candidate["samples"] == 512, "Result binding mismatch")
    require(window.t0 <= admission["start"] <= admission["at"] <= batch["at"] <= admission["start"] + SYNC
            and batch["at"] + STOP_MARGIN < window.t0 + ENTRY and
            batch["at"] <= pending["finished"] < window.t0 + WORK and
            pending["finished"] <= gpu.end + SKEW and gpu.end <= terminal["at"] + SKEW
            and terminal["at"] <= cpu.end + SKEW and terminal["at"] < window.t0 + HARD
            and 0 < actual <= reserved <= RESERVE
            and 0 < admission["seq"] <= batch["seq"] <= pending["seq"] <= terminal["seq"] <= HARD,
            "Bad terminal coverage")
    risk = read("risk")
    chain, last, restart = digest(["0" * 64, risk]), None, 0
    for seq in range(1, terminal["seq"] + 1):
        pulse = read(f"pulse-{seq}")
        lease = Lease(**pulse)
        require(lease.key == key and lease.guard == cpu.jid and lease.jid == gpu.jid
                and lease.need == risk["projected_seconds"] and risk["reserve_seconds"] == RESERVE
                and lease.seq == seq and lease.expires == lease.issued + TTL
                and lease.deadline == window.t0 + HARD
                and restart <= lease.restart <= min(restart + 1, gpu.restart)
                and (last is None or 0 <= lease.issued - last < TTL), "Broken guard trace")
        if admission["seq"] <= seq < batch["seq"]:
            require(lease.phase in ("CONFIGURING", "RUNNING") and lease.restart == gpu.restart,
                    "Unprotected batch handoff")
        if batch["seq"] <= seq <= pending["seq"]:
            require(lease.phase == "RUNNING" and lease.restart == gpu.restart and
                    lease.cutoff == min(window.t0 + WORK, gpu.start + WALL),
                    "No covering lease")
        for target, field in ((admission, "at"), (batch, "at"), (pending, "finished")):
            if seq == target["seq"]:
                require(lease.issued <= target[field] + SKEW < lease.expires
                        and target[field] + STOP_MARGIN < lease.cutoff, "Expired handshake")
                if field == "at":
                    require(0 < lease.need < lease.cutoff - batch["at"] - STOP_MARGIN,
                            "Insufficient window at entry")
        chain, last, restart = digest([chain, pulse]), lease.issued, lease.restart
    require(chain == terminal["chain"] and 0 <= terminal["at"] - last < TTL, "Incomplete chain")
    bounded(verify_outputs, out, candidate, gpu.jid, timeout=30)
    return dict(terminal_verified=True, candidate=digest(candidate), seconds=actual,
                conservative_seconds=reserved)
