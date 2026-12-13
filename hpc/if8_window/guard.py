"""No Slurm client. The review harness supplies snapshots and a simulated compare-and-cancel."""
import hashlib
import json
import os
import queue
import signal
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from .policy import (DEFER, ENTRY, GPU, HARD, LATEST_CONFIG, RESERVE, SKEW, STOP_MARGIN, WALL, WORK,
                     END_STATES, Refused, ledger, preconditions, require)

TTL, TICK, IO_TIMEOUT = 8, 2, 1
TERMINAL_MARGIN = 30


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def bounded(fn, *args, timeout=IO_TIMEOUT):
    """Bound the caller even if an underlying filesystem operation never returns."""
    results = queue.Queue(maxsize=1)

    def worker():
        try:
            results.put((True, fn(*args)))
        except BaseException as exc:
            results.put((False, exc))

    threading.Thread(target=worker, daemon=True).start()
    try:
        ok, value = results.get(timeout=timeout)
    except queue.Empty as exc:
        raise TimeoutError("Blocked operation") from exc
    if not ok:
        raise value
    return value


class Clock:
    def __init__(self, wall=time.time, monotonic=time.monotonic):
        self.wall, self.monotonic = wall, monotonic
        self.t, self.m = wall(), monotonic()
        self.last = self.t

    def __call__(self):
        now = self.wall()
        expected = self.t + self.monotonic() - self.m
        require(abs(expected - now) <= SKEW and now >= self.last, "Clock regression or skew")
        self.last = now
        return max(now, expected)


@contextmanager
def interrupted():
    def stop(*_):
        raise InterruptedError("Supervisor terminated")
    signals = [signal.SIGTERM, signal.SIGINT]
    if hasattr(signal, "SIGHUP"):
        signals.append(signal.SIGHUP)
    original = {s: signal.signal(s, stop) for s in signals}
    try:
        yield
    finally:
        for sig, handler in original.items():
            signal.signal(sig, handler)


def _lease_reader(path):
    if os.name != "nt":
        return path.open("rb")
    import _winapi
    import msvcrt

    def shared(name, flags):
        # CPython's default Windows opener omits FILE_SHARE_DELETE.
        handle = _winapi.CreateFile(name, _winapi.GENERIC_READ, 1 | 2 | 4, 0,
                                    _winapi.OPEN_EXISTING, 0, 0)
        try:
            return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            _winapi.CloseHandle(handle)
            raise

    return open(path, "rb", opener=shared)


def _replace_lease(source, destination):
    if os.name != "nt":
        return source.replace(destination)
    import _winapi
    import ctypes
    from ctypes import wintypes

    # MoveFileExW (Path.replace) can still deny replacing an open destination
    # even when all readers share DELETE. Request POSIX atomic rename semantics.
    name = str(destination.absolute())
    size = len(name.encode("utf-16-le"))

    class RenameInfo(ctypes.Structure):
        _fields_ = [("Flags", wintypes.DWORD), ("RootDirectory", wintypes.HANDLE),
                    ("FileNameLength", wintypes.DWORD), ("FileName", wintypes.WCHAR * (size // 2 + 1))]

    info = RenameInfo(1 | 2, None, size, name)  # REPLACE_IF_EXISTS | POSIX_SEMANTICS
    rename = ctypes.WinDLL("kernel32", use_last_error=True).SetFileInformationByHandle
    rename.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    rename.restype = wintypes.BOOL
    handle = _winapi.CreateFile(str(source), 0x10000, 7, 0, _winapi.OPEN_EXISTING, 0, 0)  # DELETE
    try:
        if not rename(handle, 22, ctypes.byref(info), ctypes.sizeof(info)):  # FileRenameInfoEx
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        _winapi.CloseHandle(handle)


class Store:
    """Fresh namespace, exclusive create and a permanent revocation marker."""
    def __init__(self, root):
        self.root = Path(root) / "if8-window-v1.once"
        self.directory = None

    def refresh(self):
        require(not self.root.is_symlink(), "Invalid lease directory")
        info = self.root.stat()
        current = info.st_dev, info.st_ino
        if self.directory is None:
            self.directory = current
        require(self.directory == current, "Changed lease directory")

    def active(self):
        self.refresh()
        try:
            (self.root / "revoked").lstat()
        except FileNotFoundError:
            return
        raise Refused("Revoked")

    def reserve(self):
        self.root.mkdir(mode=0o700)
        self.refresh()

    def put(self, name, data, replace=False):
        # The heartbeat cannot overwrite a later heartbeat, even after a delayed write.
        tmp = self.root / (name + ".part")
        with tmp.open("x", encoding="ascii") as f:
            json.dump(dict(payload=data, digest=digest(data)), f, sort_keys=True, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        final = self.root / name
        if replace:
            self.active()
            if name == "lease":
                _replace_lease(tmp, final)
            else:
                tmp.replace(final)
            try:
                self.active()
            except BaseException:
                # Includes the delayed replace of a timed-out writer. A one-shot
                # namespace cannot be reused by another run.
                final.unlink(missing_ok=True)
                raise
        else:
            os.link(tmp, final)
            tmp.unlink()

    def read(self, name):
        # stat distinguishes a missing marker from an error reaching shared storage.
        self.active()
        data = self.record(name)
        self.active()
        return data

    def record(self, name):
        self.refresh()
        path = self.root / name
        for _ in range(2 if name == "lease" else 1):
            with (_lease_reader(path) if name == "lease" else path.open("rb")) as f:
                raw = f.read(65537)
                require(len(raw) <= 65536, "Oversized record")
                if os.path.samestat(path.lstat(), os.fstat(f.fileno())):
                    break
        else:
            raise Refused("Replaced record")
        doc = json.loads(raw)
        require(doc["digest"] == digest(doc["payload"]), "Corrupt record")
        return doc["payload"]

    def revoke(self):
        self.refresh()
        try:
            (self.root / "revoked").touch(exist_ok=True)
        finally:
            (self.root / "lease").unlink(missing_ok=True)


@dataclass(frozen=True)
class Attempt:
    restart: int
    db: str
    seconds: int
    batch: bool = False


@dataclass(frozen=True)
class Lease:
    key: str
    guard: str
    jid: str
    restart: int
    seq: int
    issued: float
    expires: float
    cutoff: float
    deadline: int
    phase: str
    charge: int
    need: float


def binding_id(window, identity):
    return digest([window.tag, window.cpu.identity(), window.package_sha, identity])


def identity_ok(window, identity, job):
    return (job.identity() == identity and job.name == window.tag and job.partition == GPU
            and job.nodes == job.gpus == 1 and job.limit == WALL
            and job.deadline == window.t0 + HARD)


class Guard:
    """CPU state machine. The only provider is an offline fake, never a scheduler CLI."""
    def __init__(self, window, store, scheduler, now):
        self.w, self.store, self.scheduler, self.now = window, store, scheduler, now
        self.identity = self.entered = self.bound = None
        self.last = self.seq = self.errors = 0
        self.charges, self.observed, self.completed = {}, {}, {}
        self.closed = self.healthy = self.owns = False
        self.chain = "0" * 64
        self.last_pulse = self.running = None

    def prepare(self, cpu, evidence):
        require(not self.closed and not self.healthy and getattr(self.scheduler, "simulated", False)
                is True, "Offline preparation only")
        if hasattr(self.scheduler, "consume"):
            self.scheduler.consume(evidence)
        prior = bounded(lambda: ledger(*self.scheduler.prior_records()))
        require(prior == evidence.prior, "Changed allocations")
        t = self.now()
        self.w.ready(cpu, t, initial=True)
        preconditions(evidence, cpu.user, cpu.jid, t)
        if evidence.queue_jobs:
            require(evidence.queue_jobs[evidence.queue.index(cpu.jid)] == cpu, "Guard snapshot changed")
        bounded(self.store.reserve)
        self.owns = True
        self.prepared_at = t
        self.expires = min(t + 30, evidence.measured + 30, self.w.t0 + 60)
        self.need = evidence.projected_seconds
        notice = dict(basis=evidence.timing_basis, projected_seconds=self.need,
                      cpu_reclaim_seconds=evidence.cpu_reclaim_seconds,
                      disclosed=sorted(evidence.disclosed), reserve_seconds=RESERVE,
                      queue=evidence.queue_raw, portal=evidence.portal,
                      identities=[asdict(j) for j in evidence.queue_jobs])
        bounded(self.store.put, "risk", notice)
        self.chain = digest([self.chain, notice])
        self.healthy = True

    def bind(self, gpu, submitted):
        require(self.healthy and self.identity is None and not self.closed, "Single binding")
        # Establish exact ownership before attempting any emergency cleanup.
        if (gpu.user == self.w.cpu.user and gpu.account == self.w.cpu.account and
                gpu.partition == GPU and gpu.name == self.w.tag and gpu.jid.isdigit()
                and int(gpu.jid) > int(self.w.cpu.jid) and self.w.t0 - SKEW <= submitted <= self.now()
                and self.w.t0 <= gpu.submit and abs(gpu.submit - submitted) <= SKEW
                and (gpu.original or gpu.submit) == gpu.submit):
            self.identity = gpu.identity()
        try:
            require(self.prepared_at <= submitted <= self.expires,
                    "Expired preflight")
            self.w.binding(gpu, submitted, self.now())
            require(self.identity == gpu.identity(), "Unverified binding")
            self.key = binding_id(self.w, self.identity)
            self.bound = self.now()
            bounded(self.store.put, "bound", dict(key=self.key, jid=gpu.jid, guard=self.w.cpu.jid))
            self.w.binding(gpu, submitted, self.now())
        except BaseException:
            self.abort()
            raise

    def abort(self):
        if self.closed:
            return
        self.closed, self.healthy = True, False
        if not self.owns:
            return  # preparation lost the exclusive lock, never revoke the winner
        try:
            bounded(self.store.revoke)
        finally:
            # The provider must check the entire original identity at cancellation time,
            # including the original submit stamp. There is no PENDING-only filter.
            if self.identity is not None:
                current = bounded(self.scheduler.lookup, self.identity[0])
                if current.identity() == self.identity and current.phase not in END_STATES:
                    bounded(self.scheduler.cancel_if_same, self.identity)

    def account(self, gpu, history, t):
        require(type(gpu.restart) is int and self.last <= gpu.restart <= self.last + 1,
                "Unobserved restart")
        require(self.entered in (None, gpu.restart), "Restart after batch")
        seen = {}
        for a in history:
            require(a.db.isdigit() and type(a.seconds) is int and a.seconds >= 0
                    and not a.batch, "Invalid prior attempt or batch restart")
            if a.restart in seen:
                require(seen[a.restart] == a, "Conflicting allocation")
            seen[a.restart] = a
        require(set(seen) == set(range(gpu.restart)) and len({a.db for a in seen.values()}) == len(seen),
                "Missing or duplicate attempt")
        for n, a in seen.items():
            require(self.completed.setdefault(n, a) == a, "History changed")
            if n not in self.charges:
                observed = max(a.seconds, self.observed.get(n, 0))
                require(observed > 0 and self.last_pulse is not None, "Unpriced attempt")
                self.charges[n] = observed + int(t - self.last_pulse) + 1
        self.last = gpu.restart
        if gpu.phase == "CONFIGURING":
            require(max(gpu.eligible, self.identity[-1] + DEFER) - SKEW <= gpu.start <= t + SKEW and
                    gpu.start < self.w.t0 + LATEST_CONFIG and self.entered is None,
                    "Bad or late allocation time")
            self.observed[self.last] = max(int(t - gpu.start), self.observed.get(self.last, 0))
        charge = sum(self.charges.values())
        if self.entered is None:
            charge += self.observed.get(self.last, 0)
        require(charge + WALL + (HARD - WORK) + STOP_MARGIN < RESERVE, "Cost reserve exceeded")
        return charge

    def tick(self):
        require(not self.closed and self.identity is not None, "Unbound or finished")
        try:
            try:
                cpu, gpu, history, batch = bounded(self.scheduler.snapshot, self.identity)
            except (TimeoutError, ConnectionError):
                self.errors += 1
                t = self.now()
                if (self.errors >= 2 or self.last_pulse is None or t - self.last_pulse >= TTL - TICK
                        or t + STOP_MARGIN >= self.w.t0 + (ENTRY if self.entered is None else WORK)):
                    raise
                return
            self.errors = 0
            t = self.now()
            self.w.ready(cpu, t)
            require(identity_ok(self.w, self.identity, gpu), "Identity changed")
            if self.running is not None:
                require(gpu.restart == self.running.restart and gpu.start == self.running.start
                        and gpu.phase in END_STATES | {"RUNNING", "COMPLETING"},
                        "Allocation changed after RUNNING")
            if gpu.phase == "RUNNING":
                self.running = gpu
            require(0 <= t - (self.last_pulse or self.bound) < TTL, "Heartbeat gap")
            require(t + SKEW < self.w.t0 + HARD, "Absolute deadline")
            require(t < self.w.cpu.end - TERMINAL_MARGIN, "Guard time exhausted")
            if batch:
                require(type(batch) is dict and batch.get("key") == self.key and
                        batch.get("restart") == gpu.restart and
                        gpu.start - SKEW <= batch["at"] <= t + SKEW and
                        batch["at"] < self.w.t0 + ENTRY - SKEW and
                        self.entered in (None, gpu.restart) and gpu.restart == self.last,
                        "Invalid batch claim")
                if self.entered is None:
                    require(t + SKEW < self.w.t0 + ENTRY, "Late initial handshake")
                    self.entered, self.batch = gpu.restart, batch
                require(self.batch == batch, "Batch changed")
            else:
                require(self.entered is None, "Lost batch record")
            charge = self.account(gpu, history, t)
            if gpu.phase in END_STATES:
                self.finish(gpu, charge, t)
                return
            if self.entered is None:
                require(t + STOP_MARGIN < self.w.t0 + ENTRY and gpu.phase in
                        {"PENDING", "CONFIGURING", "RUNNING"}, "No entry time or held")
                if gpu.phase == "PENDING":
                    require(max(t, gpu.eligible) < self.w.t0 + LATEST_CONFIG, "Requeue too late")
            else:
                require(gpu.phase in {"RUNNING", "COMPLETING"}, "Requeue after entry")
            cutoff = self.w.t0 + WORK
            if gpu.phase in {"RUNNING", "COMPLETING"}:
                require(max(gpu.eligible, self.identity[-1] + DEFER) - SKEW <= gpu.start <= t + SKEW and
                        gpu.start < self.w.t0 + LATEST_CONFIG and gpu.end == gpu.start + WALL,
                        "Invalid running interval")
                cutoff = min(cutoff, gpu.end)
                if self.entered is None:
                    require(t + self.need + STOP_MARGIN < cutoff, "Insufficient remaining runtime")
            require(t + STOP_MARGIN < cutoff, "Stop before walltime")
            self.seq += 1
            lease = Lease(self.key, cpu.jid, gpu.jid, gpu.restart, self.seq, t,
                          t + TTL, cutoff, self.w.t0 + HARD, gpu.phase, charge, self.need)
            self.chain = digest([self.chain, asdict(lease)])
            bounded(self.store.put, f"pulse-{self.seq}", asdict(lease))
            bounded(self.store.put, "lease", asdict(lease), True)
            self.last_pulse = t
        except BaseException:
            self.abort()
            raise

    def finish(self, gpu, charge, t):
        if gpu.phase != "COMPLETED":
            bounded(self.store.revoke)
            self.closed, self.healthy = True, False
            raise Refused("Unsuccessful terminal: " + gpu.phase)
        require(self.last_pulse is not None and self.entered == gpu.restart
                and gpu.phase == "COMPLETED" and t < self.w.t0 + HARD, "Unsuccessful terminal")
        pending = bounded(self.store.read, "pending")
        require(pending["key"] == self.key and pending["restart"] == self.entered
                and pending["finished"] <= t + SKEW and pending["finished"] < self.w.t0 + WORK
                and pending["seq"] <= self.seq, "Missing or invalid final handshake")
        bounded(self.store.revoke)
        bounded(self.store.put, "terminal", dict(key=self.key, restart=self.entered, at=t,
                seq=self.seq, chain=self.chain, pending=digest(pending), charge=charge,
                attempts=[asdict(self.completed[i]) for i in range(self.entered)]))
        self.closed, self.healthy = True, False

    def run(self, wait=time.sleep):
        try:
            with interrupted():
                while not self.closed:
                    start = time.monotonic()
                    self.tick()
                    if not self.closed:
                        wait(max(0, TICK - (time.monotonic() - start)))
        finally:
            if not self.closed:
                self.abort()

    def exercise(self, cpu, evidence, simulated_binding, wait):
        """Single offline lifecycle, including the signal window around binding."""
        try:
            with interrupted():
                self.prepare(cpu, evidence)
                gpu, submitted = bounded(simulated_binding)
                self.bind(gpu, submitted)
                self.run(wait)
        finally:
            if not self.closed:
                self.abort()
