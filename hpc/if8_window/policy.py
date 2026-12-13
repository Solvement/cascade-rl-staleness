"""Pure short-window rules. All stamps are UTC seconds from the controller."""
import csv
import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

ACCOUNT = "cs_gy_6923-2026fa"
CPU, GPU = "n2c48m24", "c12m85-a100-1"
DEFER, BIND_MIN, ENTRY, WALL, WORK, HARD = 180, 120, 420, 1080, 1500, 1590
CLEAN, CPU_MAX, RESERVE, SKEW = 300, 1920, 1800, 2
TERM_GRACE, KILL_WAIT = 5, 1
# Poll gap, entire bounded group teardown, revocation I/O, skew and one spare second.
STOP_TIMEOUT = TERM_GRACE + KILL_WAIT + 1
STOP_MARGIN = 5 + STOP_TIMEOUT + 1 + SKEW + 1
BOOT_ALLOWANCE = 130  # 75821's longest failed provisioning interval was 128 seconds
LATEST_CONFIG = ENTRY - STOP_MARGIN - BOOT_ALLOWANCE
PRIOR, FAILED, LEFT = 7523, 6376, 10477
GPU_DIGEST = "d78b1a887c01e62bcaebcb1918b326886a37d17fdeec1f0f2eb0343dfcce99d6"
END_STATES = {"COMPLETED", "FAILED", "NODE_FAIL", "DEADLINE", "OUT_OF_MEMORY",
              "CANCELLED", "TIMEOUT", "BOOT_FAIL", "PREEMPTED", "REVOKED"}


class Refused(ValueError):
    pass


def require(ok, why):
    if not ok:
        raise Refused(why)


def epoch(value):
    # Data collectors must set TZ=UTC. Reject unqualified local wall times.
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(dt.tzinfo is not None and dt.microsecond == 0, "Timezone or second precision")
    return int(dt.timestamp())


def stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def ledger(live_rows, cpu_states, csv_rows):
    """Compare the full 5f2807a cohort, including unallocated rows and steps."""
    ordered = sorted(live_rows)
    normalized = ("\n".join(ordered) + "\n").encode()
    require(hashlib.sha256(normalized).hexdigest() == GPU_DIGEST,
            "Missing, changed or duplicate Slurm rows")
    rows = [line.split("|") for line in ordered]
    parents = [r for r in rows if r[0].isdigit()]
    require(len({r[1] for r in parents}) == len(parents), "Duplicate DBIndex")
    assigned = [(r[0], r[3].split()[0], r[4], int(r[6])) for r in parents if
                "gres/gpu=1" in r[10].split(",")]
    expected = [(r["job_id"], r["state"], r["start_utc"], int(r["seconds"])) for r in csv_rows]
    require(len(assigned) == 61 and Counter(assigned) == Counter(expected), "Allocation mismatch")
    states = {r[0]: r[3].split()[0] for r in sorted(parents, key=lambda r: int(r[2]))}
    require(states["74989"] == "FAILED" and states["75821"] == "CANCELLED"
            and cpu_states.get("74986") == "COMPLETED" and cpu_states.get("75819") == "CANCELLED",
            "Both earlier diagnostic/guard pairs must be terminal")
    actual = sum(a[3] for a in assigned)
    provisioning = sum(a[3] for a in assigned if a[1] in ("REQUEUED", "CANCELLED"))
    last = sum(a[3] for a in assigned if a[0] == "75821")
    correction = 118 + (1064 - last)
    require((actual, last, actual + correction, provisioning + correction)
            == (7269, 928, PRIOR, FAILED), "Reconcile historical reserves")
    return actual + correction, provisioning + correction


def records(root):
    rows = (root / "docs/g0/window-gpu.psv").read_text().splitlines()
    account = (root / "docs/g0/window-account.txt").read_bytes()
    require(hashlib.sha256(account).hexdigest() ==
            "e05c508a9be48182861203e2d958bb21e8a2b7ad0de0bc69aff468034ddc28ae",
            "Changed CPU or association history")
    cpu = {r[0]: r[3].split()[0] for r in map(lambda s: s.split("|"), account.decode().splitlines())
           if len(r) == 13 and r[0].isdigit()}
    path = root / "docs/plan/e0-attempts.csv"
    require(hashlib.sha256(path.read_bytes()).hexdigest() ==
            "7009847e7de323e46d137364c6e2a89ffa1bdb1250b7c18d6f4ae34208f1dc8a",
            "Changed historical ledger")
    with path.open(newline="") as f:
        return rows, cpu, list(csv.DictReader(f))


def baseline(root):
    return ledger(*records(root))


@dataclass(frozen=True)
class Evidence:
    measured: int
    association: str
    user: str
    limit: int
    raw: int
    outstanding: int
    queue: tuple
    # Records are (node, boot, slurmd registration, RUNNING start, state, partition, gres).
    nodes: tuple
    excluded: frozenset
    course_reviewed: bool
    projected_seconds: float
    prior: tuple
    prohibition: bool | None = None
    independent_guard: bool = False
    share_checked: bool = False
    timing_basis: str = ""
    cpu_reclaim_seconds: int | None = None
    disclosed: frozenset = frozenset()
    # Before any submission the only optional peer is the registered zero-GPU portal.
    portal: tuple | None = None   # immutable (jid, SubmitTime) from the initiating session
    queue_raw: str = ""
    queue_jobs: tuple = ()


def queue_proof(e, owner, cpu_id, now):
    if not e.queue_raw and not e.queue_jobs and e.portal is None:
        require(e.queue == (cpu_id,), "Another or unverified job")
        return  # legacy simulation with no portal
    require(len(e.queue) in (1, 2) and len(set(e.queue)) == len(e.queue)
            and cpu_id in e.queue and len(e.queue_jobs) == len(e.queue),
            "Unknown, missing or duplicate queue entries")
    rows = e.queue_raw.splitlines()
    require(len(rows) == len(e.queue), "Incomplete queue evidence")
    for jid, j, row in zip(e.queue, e.queue_jobs, rows, strict=True):
        require(row.split("|") == [jid, owner, ACCOUNT, "RUNNING"] and
                j.jid == jid and jid.isdigit() and j.user == owner and j.account == ACCOUNT
                and j.partition == CPU and j.gpus == 0 and j.nodes == 1 and j.restart == 0
                and j.phase == "RUNNING" and 0 < j.submit <= j.start <= now + SKEW and now < j.end
                and j.original in (0, j.submit), "Queue identity or resources")
        if jid == cpu_id:
            require(j.name == "IF8w-guard", "Unexpected guard name")
        else:
            require(j.name == "ood-jupyter" and e.portal == (jid, j.submit)
                    and int(jid) < int(cpu_id), "Unregistered portal")


def risks(e):
    """Facts about uncertainty for review. This does not grant execution rights."""
    require(e.timing_basis in {"first-run scenario", "measured IF8"}, "Missing timing basis")
    required = {"early CPU loss", "incomplete checkpoint", "1800s exposure"}
    if e.cpu_reclaim_seconds is None:
        required.add("unknown reclamation")
    else:
        require(type(e.cpu_reclaim_seconds) is int and e.cpu_reclaim_seconds >= CPU_MAX,
                "Known CPU lifetime too short")
    if e.timing_basis == "first-run scenario":
        required.add("unmeasured IF8")
    require(isinstance(e.disclosed, frozenset) and required <= e.disclosed, "Unrecorded risks")
    require(type(e.projected_seconds) in (int, float) and math.isfinite(e.projected_seconds)
            and 0 < e.projected_seconds < WALL - BOOT_ALLOWANCE - STOP_MARGIN,
            "Insufficient time after provisioning")


def preconditions(e, owner, cpu_id, now):
    require(e.prior == (PRIOR, FAILED), "Reconcile ledger")
    require(e.user == owner and e.association == ACCOUNT and 0 <= now - e.measured <= 30,
            "Stale or foreign association")
    queue_proof(e, owner, cpu_id, now)
    require(all(type(x) is int and x >= 0 for x in (e.limit, e.raw, e.outstanding))
            and e.limit == 18000 and e.raw >= 865, "Unknown course balance")
    free = (e.limit - e.raw - e.outstanding) * 60
    require(free >= RESERVE and LEFT >= RESERVE and
            FAILED + RESERVE <= min(72000, free * 15 // 100), "Insufficient global budget")
    require(e.course_reviewed is True and e.prohibition is False and e.independent_guard is True
            and e.share_checked is True, "Course, guard or association not verified")
    risks(e)
    recent_failures = {"b-19-" + str(n) for n in (85, 81, 57, 109, 83, 130, 117, 103, 98)}
    cold = {node: start for node, boot, registered, start, state, part, gres in e.nodes
            if node not in e.excluded | recent_failures and node.startswith("b-19-") and part == GPU
            and gres == "gpu:a100:1" and state == "RUNNING"
            and boot <= registered <= start <= boot + 180 and 0 <= now - start <= 600}
    require(len(cold) >= 2 and now - max(cold.values()) <= 300, "Cold starts unverified")
    return free - RESERVE


@dataclass(frozen=True)
class Job:
    jid: str
    user: str
    account: str
    partition: str
    name: str
    submit: int
    restart: int
    phase: str
    start: int
    end: int
    limit: int
    eligible: int = 0
    deadline: int = 0
    # The original submit stamp and attempt submit stamp differ after a requeue.
    original: int = 0
    gpus: int = 0
    nodes: int = 1

    def identity(self):
        return self.jid, self.user, self.account, self.partition, self.name, self.original or self.submit


@dataclass(frozen=True)
class Window:
    cpu: Job
    created: int
    package_sha: str

    @property
    def t0(self):
        return self.cpu.start

    @property
    def tag(self):
        return f"IF8w-{self.cpu.jid}-{self.t0}"

    def ready(self, current, now, initial=False):
        require(current.identity() == self.cpu.identity() and current.start == self.t0
                and current.partition == CPU and current.account == ACCOUNT and current.gpus == 0
                and current.name == "IF8w-guard" and current.jid.isdigit() and current.user
                and current.nodes == 1 and current.phase == "RUNNING" and current.restart == 0
                and (current.end, current.limit) == (self.cpu.end, self.cpu.limit)
                and self.cpu.restart == 0, "Guard identity or restart")
        require(self.t0 + HARD + CLEAN <= current.end <= self.t0 + current.limit
                and current.limit <= CPU_MAX and self.t0 <= now + SKEW and now < current.end,
                "Inadequate guard coverage")
        if initial:
            require(0 <= now - self.created <= 300 and now - self.t0 <= 60, "Expired plan")
            require(len(self.package_sha) == 64 and int(self.package_sha, 16) > 0, "Package hash")

    def binding(self, gpu, submitted, now):
        require(gpu.user == self.cpu.user and gpu.account == ACCOUNT and gpu.partition == GPU
                and gpu.jid.isdigit() and int(gpu.jid) > int(self.cpu.jid)
                and gpu.name == self.tag and gpu.gpus == gpu.nodes == 1
                and gpu.submit == (gpu.original or gpu.submit) and self.t0 <= gpu.submit
                and self.t0 - SKEW <= submitted <= now
                and abs(gpu.submit - submitted) <= SKEW, "Unbound job")
        require(gpu.phase == "PENDING" and gpu.restart == 0 and gpu.limit == WALL
                and gpu.deadline == self.t0 + HARD and gpu.eligible - now >= BIND_MIN
                and abs(gpu.eligible - submitted - DEFER) <= SKEW
                and gpu.eligible + STOP_MARGIN < self.t0 + ENTRY, "Invalid deferred binding")
        return gpu.identity()
