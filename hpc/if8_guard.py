"""Single-use, pre-batch-only Slurm retry budget for the G0 IF diagnostic (UTC)."""
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from . import g0_segment as sl
else:
    import g0_segment as sl

ROOT = Path("logs/if8-after-74989.once")
PLAN = Path("logs/if8-after-74989.json")
BARRIER = ROOT / "batch"
LEASE = ROOT / "lease"
WALL, WAIT, CONFIG = 3600, 21600, 7200
MARGIN = 180
PREVIOUS, FAILED = 6459, 5312
NOW = sl.now
require = sl.require


def atomic(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, sort_keys=True))
    pending.replace(path)


def costs(spent, remaining, failed):
    # Reserve a whole run plus cancellation latency, even if the guard has
    # already observed a successful launch. No later launch can use that reserve.
    cap = min(CONFIG, 18000 - spent - WALL - MARGIN, int(0.15 * remaining * 60) - failed,
              1200 * 60 - failed, remaining * 60 - WALL - MARGIN)
    require(cap > MARGIN, "Insufficient verified allowance")
    return cap


def budget():
    user = os.environ["USER"]
    rows = sl.call("sacct", "-DX", "-nP", "-u", user, "-A", sl.ACCOUNT,
                   "-S", "2026-12-11T23:00:00", "-o", "JobID,Partition,State,ElapsedRaw,AllocTRES")
    charges = []
    closed = set()
    for row in rows.splitlines():
        key, part, state, elapsed, tres = row.split("|")
        if (key, state) in {("74989", "FAILED"), ("74986", "COMPLETED")}:
            closed.add(key)
        if part == sl.PART and "gres/gpu=1" in tres:
            charges.append(int(elapsed))
    require(closed == {"74989", "74986"} and len(charges) == 52 and sum(charges) + 118 == PREVIOUS,
            "Reconcile changed or incomplete E0 accounting before submitting")
    share = sl.call("sshare", "-u", user, "-A", sl.ACCOUNT, "-Pn", "-o", "User,GrpTRESMins,GrpTRESRaw")
    who, limit, used = share.split("|")
    require(who == user, "Unexpected association")
    left = int(re.search(r"gres/gpu=(\d+)", limit)[1]) - int(re.search(r"gres/gpu=(\d+)", used)[1])
    return left, costs(PREVIOUS, left, FAILED)


def request(p):
    return ["--requeue", "--begin=now+240", "--deadline=" + sl.stamp(p["deadline"]),
            "--time=01:00:00", "--nodes=1", "--ntasks=1", "--cpus-per-task=8",
            "--mem=64G", "--open-mode=append", "--account=" + sl.ACCOUNT,
            "--partition=" + sl.PART, "--gres=gpu:1", "--exclude=" + p["exclude"],
            "-J", sl.GPU_NAME, "hpc/if8.sbatch"]


def plan():
    require(not ROOT.exists() and not PLAN.exists(), "Existing single-use plan")
    jupyter = sl.check_queue()
    left, cap = budget()
    p = sl.capacity()
    created = NOW()
    p.update(created=created, deadline=created + WAIT + WALL - MARGIN, jupyter=jupyter,
             remaining=left, config_cap=cap)
    args = ["sbatch", "--test-only", *request(p)]
    sl.log(" ".join(args))
    msg = sl.call(*args)
    sl.log(msg)
    match = re.search(r"to start at ([0-9T:-]+).* on nodes (b-19-\d+) in partition " + sl.PART, msg)
    require(match and match[2] in sl.POOL and match[2] not in
            sl.call("scontrol", "show", "hostnames", p["exclude"]).splitlines()
            and sl.epoch(match[1]) + WALL + MARGIN < p["deadline"], "Ineligible estimate")
    p["estimate"] = msg
    with PLAN.open("x") as output:
        json.dump(p, output, indent=2)
    sl.log("starts", len(p["recent"]), "cold candidates", p["cold"], "remaining", left,
           "config cap", cap, "CPU must cover", sl.stamp(p["deadline"] + 1800))


class Ledger:
    """One high-water mark per Slurm attempt. Never add job-step duplicates."""
    def __init__(self, first, cap):
        self.first = first
        self.cap = cap
        self.previous = first
        self.failed = {}
        self.active = {}
        self.batch = None
        self.last = 0
        self.db = {}
        self.unseen = set()

    def observe(self, jid, state, history, t):
        restart = int(state["Restarts"])
        phase = state["JobState"]
        require(self.previous <= t and restart >= self.last, "Clock/restart regression")
        for line in history.splitlines():
            key, db, n, part, status, elapsed, start, end, _, submit = line.split("|")
            if key not in (jid, jid + ".batch") or sl.epoch(submit) < self.first - 5:
                continue
            if key.endswith(".batch"):
                # The current batch may be visible in sacct before scontrol catches up.
                self.batch = self.db.get(db, restart)
                continue
            require(part == sl.PART and n.isdigit() and db.isdigit(), "Unverified history")
            number = int(n)
            require(number <= restart, "Controller/accounting race")
            self.db[db] = number
            if number < restart or status.startswith("REQUEUED"):
                seconds = int(elapsed)
                if start not in ("None", "Unknown") and end not in ("None", "Unknown"):
                    seconds = max(seconds, sl.epoch(end) - sl.epoch(start))
                # Preserve observed CF even when the accounting row collapsed to zero.
                self.failed[number] = max(self.failed.get(number, 0), seconds,
                                          self.active.get(number, 0))
        if self.batch is None:
            for number in range(self.last, restart):
                previous = max(self.failed.get(number, 0), self.active.get(number, 0))
                if not previous:
                    self.unseen.add(number)
                # A transition between two reads could hide the end or the entire attempt.
                self.failed[number] = previous + max(1, t - self.previous)
            if phase == "CONFIGURING":
                start = sl.epoch(state["StartTime"])
                require(self.first - 5 <= start <= t, "Bad configuring start")
                self.active[restart] = max(self.active.get(restart, 0), t - start)
        self.last, self.previous = restart, t

    def charge(self):
        return sum(self.failed.values()) + (self.active.get(self.last, 0)
                                            if self.batch is None and self.last not in self.failed else 0)

    def stop(self, phase, t):
        if self.batch is not None:
            return self.last != self.batch or phase in {"PENDING", "REQUEUED", "REQUEUE_HOLD"}
        return (t - self.first >= WAIT - MARGIN or self.charge() >= self.cap - MARGIN
                or bool(self.unseen))


def history(jid, first):
    return sl.call("sacct", "-D", "-nP", "-u", os.environ["USER"], "-A", sl.ACCOUNT,
                   "-j", jid, "-S", sl.stamp(first - 5),
                   "-o", "JobID,DBIndex,Restarts,Partition,State,ElapsedRaw,Start,End,NodeList,Submit")


def claim():
    """GPU and guard compete for the same atomic directory, even across NFS clients."""
    try:
        BARRIER.mkdir()
    except FileExistsError:
        return False
    return True


def stop_request(jid, blocked):
    LEASE.unlink(missing_ok=True)
    if not blocked and not claim():
        # A batch already won the race. Do not kill it. Never run another batch.
        sl.withdraw(jid)
        return False
    sl.log("Closing unstarted GPU request", jid)
    try:
        sl.call("scancel", "--ctld", "--name=" + sl.GPU_NAME, "--user=" + os.environ["USER"],
                "--partition=" + sl.PART, "--account=" + sl.ACCOUNT, jid)
    except subprocess.SubprocessError:
        sl.log("Withdrawal unconfirmed", jid)
    return True


def monitor(jid, guard, first, p, end):
    ledger = Ledger(first, p["config_cap"])
    bound = stopping = blocked = False
    failures = 0
    while NOW() < end - 90:
        try:
            state = sl.job(jid)
            phase = state["JobState"]
            if phase in sl.TERMINAL:
                sl.log("Verified terminal", jid, phase, "provisioning estimate", ledger.charge())
                return
            if not bound:
                require(phase == "PENDING" and int(state["Restarts"]) == 0
                        and sl.epoch(state["EligibleTime"]) >= NOW() + 120
                        and sl.epoch(state["Deadline"]) == p["deadline"]
                        and state["TimeLimit"] == "01:00:00", "Bad deferred binding")
                bound = True
            # Stop consuming sacct RPCs after entry. The atomic barrier survives requeues.
            lines = history(jid, first) if ledger.batch is None else ""
            if (ROOT / "entered").is_file():
                ledger.batch = int((ROOT / "entered").read_text())
            ledger.observe(jid, state, lines, NOW())
            failures = 0
            stopping |= (ledger.stop(phase, NOW()) or "held" in state.get("Reason", "").lower()
                         or (ledger.batch is None and NOW() >= p["deadline"] - WALL))
            sl.log("Guard", guard, jid, phase, "restart", ledger.last, "batch", ledger.batch,
                   "failed", ledger.failed, "prebatch seconds", ledger.charge(), "stopping", stopping)
        except subprocess.SubprocessError:
            failures += 1
            sl.log("Query failure", jid, failures)
            if failures >= 2:
                terminal = sl.accounted_terminal(jid)
                if terminal:
                    sl.log("Verified accounting terminal", jid, terminal)
                    return
            stopping |= failures >= 3 or NOW() >= p["deadline"] - WALL
        if stopping:
            blocked = stop_request(jid, blocked)
        elif failures == 0:
            atomic(LEASE, dict(jid=jid, guard=guard, time=NOW(), first=first,
                               used=ledger.charge(), cap=ledger.cap, restart=ledger.last))
        time.sleep(15)
    raise TimeoutError("CPU cleanup margin reached")


def guard():
    cpu = os.environ["SLURM_JOB_ID"]
    p = json.loads(PLAN.read_text())
    require(0 <= NOW() - p["created"] < 600 and p["deadline"] == p["created"] + WAIT + WALL - MARGIN,
            "Stale plan")
    sl.check_queue(cpu, p["jupyter"])
    end = sl.cpu_ready(cpu, p["deadline"])
    _, cap = budget()
    p["config_cap"] = min(p["config_cap"], cap)
    ROOT.mkdir()
    first = NOW()
    sl.log("CPU ready", cpu, "end", sl.stamp(end), "GPU deadline", sl.stamp(p["deadline"]))
    result = sl.call("sbatch", "--parsable", *request(p))
    ids = re.findall(r"^(\d+)(?:;[\w.-]+)?$", result, re.MULTILINE)
    require(len(ids) == 1 and int(ids[0]) > int(cpu), "Lost scheduler response, reconcile manually")
    jid = ids[0]
    sl.log("Bound", jid, "to", cpu)
    try:
        atomic(ROOT / "ids", dict(jid=jid, guard=cpu, first=first))
        monitor(jid, cpu, first, p, end)
    except sl.WrongJob:
        raise
    except BaseException:
        stop_request(jid, False)
        raise
    finally:
        LEASE.unlink(missing_ok=True)


def gate():
    ids = json.loads((ROOT / "ids").read_text())
    jid, cpu = ids["jid"], ids["guard"]
    require(jid == os.environ["SLURM_JOB_ID"] and claim(), "Wrong job or second batch entry")
    state = sl.job(jid)
    restart = int(state["Restarts"])
    (ROOT / "entered").write_text(str(restart))
    p = json.loads(PLAN.read_text())
    sl.cpu_ready(cpu, p["deadline"])
    lease = json.loads(LEASE.read_text())
    require(lease["jid"] == jid and lease["guard"] == cpu and lease["first"] == ids["first"]
            and -5 <= NOW() - lease["time"] <= 75 and lease["restart"] == restart
            and lease["used"] + MARGIN < lease["cap"] <= CONFIG
            and NOW() < min(ids["first"] + WAIT, p["deadline"] - WALL)
            and state["JobState"] == "RUNNING" and sl.epoch(state["Deadline"]) == p["deadline"]
            and int(os.environ.get("SLURM_RESTART_COUNT", "0")) == restart, "Unprotected batch")
    sl.log("Verified first batch", jid, "restart", restart)


if __name__ == "__main__":
    def terminate(*_):
        raise InterruptedError("Guard signal")
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, terminate)
    try:
        {"plan": plan, "guard": guard, "gate": gate}[sys.argv[1]]()
    except subprocess.CalledProcessError as error:
        print(error.output, file=sys.stderr)
        raise
