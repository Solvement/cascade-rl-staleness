"""One course A100 segment. The CPU Slurm job is the only submitter and guard."""
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .g0_candidates import ACCOUNT, PART, POOL, hostlist
else:
    from g0_candidates import ACCOUNT, PART, POOL, hostlist

CPU = "n2c48m24"
GPU_NAME, GUARD_NAME = "E0-diagnostics", "E0-guard"
ROOT = Path("logs/g0-segment-74917.once")
PLAN = ROOT.with_suffix(".json")
TERMINAL = {"CANCELLED", "COMPLETED", "FAILED", "TIMEOUT", "NODE_FAIL", "BOOT_FAIL",
            "OUT_OF_MEMORY", "DEADLINE", "PREEMPTED", "REVOKED"}
WALL = 3600


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def now():
    return int(time.time())


def stamp(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def epoch(value):
    return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp())


def log(*parts):
    print(stamp(now()), *parts, flush=True)


def call(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=15).strip()


def check_queue(guard=None, jupyter=None):
    rows = call("squeue", "-hu", os.environ["USER"], "-o", "%i|%P|%j|%t").splitlines()
    if guard:
        rows.remove(f"{guard}|{CPU}|{GUARD_NAME}|R")
        require(not rows or rows == [f"{jupyter}|{CPU}|ood-jupyter|R"], "Unexpected work")
    else:
        require(len(rows) == 1 and rows[0].split("|")[1:] == [CPU, "ood-jupyter", "R"],
                "Expected only the live CPU Jupyter session")
        return rows[0].split("|")[0]


def capacity():
    """Keep ordinary powered-down cloud nodes. Drop unhealthy states and prior failures."""
    states = dict(r.split("|") for r in call("sinfo", "-Nh", "-p", PART, "-o", "%N|%t").splitlines())
    require(states.keys() == POOL, "Partition roster changed")
    bad = {n for n, state in states.items() if state not in {"idle~", "idle", "alloc"}}
    history = call("sacct", "-DX", "-nP", "-u", os.environ["USER"], "-A", ACCOUNT,
                   "-S", "2026-08-01", "-o", "Partition,State,NodeList")
    failed = {n for p, state, n in (row.split("|") for row in history.splitlines())
              if p == PART and state != "COMPLETED" and n != "None assigned"}
    require(failed <= POOL and "b-19-85" in failed, "Incomplete failure history")
    recent = {}
    nodes = call("scontrol", "-o", "show", "node", "b-19-[1-400]")
    jobs = call("squeue", "-p", PART, "-ht", "R", "-o", "%N|%T|%S|%D|%b")
    starts = {n: epoch(t) for n, state, t, count, gpu in (r.split("|") for r in jobs.splitlines())
              if state == "RUNNING" and count == "1" and gpu in {"gres/gpu:1", "gres/gpu:a100:1"}}
    seen = set()
    allowed = {"idle~": "IDLE+CLOUD+POWERED_DOWN", "idle": "IDLE+CLOUD", "alloc": "ALLOCATED+CLOUD"}
    for row in nodes.splitlines():
        f = dict(pair.split("=", 1) for pair in row.split() if "=" in pair)
        name = f["NodeName"]
        seen.add(name)
        if f["State"] != allowed.get(states[name]) or f["Gres"] != "gpu:a100:1" or f["Partitions"] != PART:
            bad.add(name)
        elif states[name] == "alloc" and name in starts:
            boot, daemon, start = epoch(f["BootTime"]), epoch(f["SlurmdStartTime"]), starts[name]
            if boot <= daemon <= start <= boot + 180 and 0 <= now() - start <= 1200:
                recent[name] = [stamp(x) for x in (boot, daemon, start)]
    excluded = bad | failed
    require(seen == POOL and excluded < POOL and len(recent) >= 2, "No verified fresh starts or scope")
    exclude = hostlist(excluded)
    require(set(call("scontrol", "show", "hostnames", exclude).splitlines()) == excluded, "Bad hostlist")
    return dict(exclude=exclude, recent=recent, rejected=len(excluded),
                cold=sum(states[n] == "idle~" for n in POOL - excluded))


def request(plan):
    return ["--no-requeue", "--begin=now+240", "--deadline=" + stamp(plan["deadline"]),
            "--time=01:00:00", "--nodes=1", "--ntasks=1", "--cpus-per-task=8", "--mem=64G",
            "--account=" + ACCOUNT, "--partition=" + PART, "--gres=gpu:1",
            "--exclude=" + plan["exclude"], "-J", GPU_NAME, "hpc/gpu.sbatch", "segment"]


def plan_once():
    jupyter = check_queue()
    require(not PLAN.exists() and not ROOT.exists(), "Prior plan or guard exists")
    plan = capacity()
    created = now()
    plan.update(created=created, deadline=created + 3 * 3600, jupyter=jupyter)
    args = ["sbatch", "--test-only", *request(plan)]
    log(" ".join(args))
    estimate = call(*args)
    log(estimate)
    match = re.search(r"to start at ([0-9T:-]+).* on nodes (b-19-\d+) in partition " + PART, estimate)
    require(match and match[2] in POOL and match[2] not in
            call("scontrol", "show", "hostnames", plan["exclude"]).splitlines(), "No eligible estimate")
    require(epoch(match[1]) + WALL + 300 <= plan["deadline"], "Estimate outside guard window")
    plan.update(estimate=estimate, node=match[2])
    with PLAN.open("x") as out:
        json.dump(plan, out, indent=2)
    log("recent", len(plan["recent"]), "excluded", plan["rejected"], "cold", plan["cold"],
        "latest start", stamp(plan["deadline"] - WALL))


class WrongJob(ValueError):
    pass


def job(jid, cpu=False):
    require(jid.isdigit() and int(jid) > 0, "Bad job ID")
    data = call("scontrol", "show", "job", jid, "-o")
    fields = dict(p.split("=", 1) for p in data.split() if "=" in p)
    if not (fields.get("JobId") == jid and fields.get("UserId", "").split("(")[0] == os.environ["USER"]
            and fields.get("Account") == ACCOUNT and fields.get("Partition") == (CPU if cpu else PART)
            and fields.get("JobName") == (GUARD_NAME if cpu else GPU_NAME)):
        raise WrongJob("Wrong job identity")
    return fields


def cpu_ready(guard, deadline):
    state = job(guard, cpu=True)
    end = epoch(state["EndTime"])
    require(state["JobState"] == "RUNNING" and state["Restarts"] == "0" and end >= deadline + 1800,
            "Guard lacks full coverage")
    return end


def withdraw(jid):
    log("Pending-only cleanup", jid)
    try:
        call("scancel", "--ctld", "--state=PENDING", "--name=" + GPU_NAME, "--user=" + os.environ["USER"],
             "--partition=" + PART, "--account=" + ACCOUNT, jid)
    except subprocess.SubprocessError:
        log("Cleanup not confirmed", jid)


def accounted_terminal(jid):
    try:
        rows = call("sacct", "-XnP", "-j", jid, "-u", os.environ["USER"], "-A", ACCOUNT,
                    "-o", "JobID,Partition,JobName,State").splitlines()
        if len(rows) == 1:
            key, part, name, state = rows[0].split("|")
            if (key, part, name) == (jid, PART, GPU_NAME) and state.split()[0] in TERMINAL:
                return state
    except (subprocess.SubprocessError, ValueError, IndexError):
        pass


def heartbeat(jid, guard):
    tmp = ROOT / "writing"
    tmp.write_text(f"{jid} {guard} {now()}")
    tmp.replace(ROOT / "lease")


def revoke():
    (ROOT / "lease").unlink(missing_ok=True)


def monitor(jid, guard, deadline, end):
    bound = False
    stopping = False
    failures = 0
    while now() < end - 90:
        try:
            state = job(jid)
            failures = 0
        except subprocess.SubprocessError:
            failures += 1
            log("Transient controller query failure", jid, failures)
            if failures >= 2:
                final = accounted_terminal(jid)
                if final:
                    return final
            if failures >= 3 or now() >= deadline - WALL:
                stopping = True
                revoke()
                withdraw(jid)
            time.sleep(15)
            continue
        phase = state["JobState"]
        restarts = int(state["Restarts"])
        log("Guard", guard, "GPU", jid, phase, "restarts", restarts, "batch log",
            Path(f"logs/{jid}.out").exists())
        if phase in TERMINAL:
            return phase
        if not bound:
            require(phase == "PENDING" and restarts == 0 and epoch(state["EligibleTime"]) >= now() + 120
                    and epoch(state["Deadline"]) == deadline and state["TimeLimit"] == "01:00:00",
                    "Deferred binding check failed")
            bound = True
        if restarts or phase.startswith("REQUEUE") or (phase == "PENDING" and now() >= deadline - WALL):
            stopping = True
        if stopping:
            revoke()
            if phase == "PENDING":
                withdraw(jid)
        else:
            heartbeat(jid, guard)
        time.sleep(15)
    raise TimeoutError("CPU cleanup boundary")


def guard_once():
    guard = os.environ["SLURM_JOB_ID"]
    plan = json.loads(PLAN.read_text())
    deadline = plan["deadline"]
    require(0 <= now() - plan["created"] < 600 and deadline == plan["created"] + 10800
            and epoch(plan["estimate"].split("to start at ")[1].split()[0]) + WALL + 300 <= deadline,
            "Stale or inconsistent plan")
    check_queue(guard, plan["jupyter"])
    end = cpu_ready(guard, deadline)
    require(Path("runs/diagnostic-merged/merge.json").is_file(), "No diagnostic merge")
    ROOT.mkdir()
    log("CPU ready", guard, "end", stamp(end), "GPU deadline", stamp(deadline))
    # This permanent lock is consumed even if the scheduler reply is lost.
    result = call("sbatch", "--parsable", *request(plan))
    ids = re.findall(r"^(\d+)(?:;[\w.-]+)?$", result, re.MULTILINE)
    require(len(ids) == 1 and int(ids[0]) > int(guard), "Unrecognized response, reconcile manually")
    jid = ids[0]
    log("Bound", jid, "to", guard)
    try:
        (ROOT / "ids").write_text(f"{jid} {guard}")
        final = monitor(jid, guard, deadline, end)
        log("Verified terminal", jid, final)
    except WrongJob:
        raise
    except BaseException:
        revoke()
        withdraw(jid)
        raise
    finally:
        revoke()


def gate():
    """Before nvidia-smi or Singularity, require a fresh lease and live independent guard."""
    jid, guard = (ROOT / "ids").read_text().split()
    require(jid == os.environ["SLURM_JOB_ID"] and os.environ.get("SLURM_RESTART_COUNT", "0") == "0",
            "Unbound or restarted segment")
    deadline = json.loads(PLAN.read_text())["deadline"]
    cpu_ready(guard, deadline)
    gpu = job(jid)
    require(gpu["JobState"] == "RUNNING" and gpu["Restarts"] == "0" and epoch(gpu["Deadline"]) == deadline
            and epoch(gpu["StartTime"]) <= deadline - WALL, "Outside protected window")
    a, b, last = (ROOT / "lease").read_text().split()
    require((a, b) == (jid, guard) and -5 <= now() - int(last) <= 75, "Missing or stale heartbeat")
    print(min(epoch(gpu["EndTime"]), now() + WALL), flush=True)


if __name__ == "__main__":
    def terminate(*_):
        raise InterruptedError("Guard signal")
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, terminate)
    try:
        {"plan": plan_once, "guard": guard_once, "gate": gate}[sys.argv[1]]()
    except subprocess.CalledProcessError as error:
        print(error.output, file=sys.stderr)
        raise
