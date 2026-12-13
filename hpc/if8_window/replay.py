"""Decoder of captured self-only command responses. No command execution or credentials."""
import re
from dataclasses import dataclass
from pathlib import Path

from .guard import Attempt
from .policy import ACCOUNT, GPU, SKEW, Job, epoch, records, require


@dataclass(frozen=True)
class Response:
    text: str
    tz: str
    status: int = 0

    def lines(self):
        # A future collector must explicitly set TZ=UTC and preserve that provenance.
        require(self.tz == "UTC" and self.status == 0, "Unverified capture")
        lines = self.text.strip().splitlines()
        require(lines and all(lines), "Missing response")
        return lines


def utc(value):
    """For checked TZ=UTC responses only. Numeric offsets are never silently stripped."""
    require(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:Z|[+-]\d\d:\d\d)?", value),
            "Bad controller time")
    return epoch(value+"Z" if len(value) == 19 else value)


def duration(value):
    require(re.fullmatch(r"\d\d:[0-5]\d:[0-5]\d", value), "Invalid time limit")
    h, m, s = map(int, value.split(":"))
    return h*3600 + m*60 + s


def gpu_amount(tres, key, *, allow_cpu=False):
    fields = {}
    for item in tres.split(","):
        name, value = item.split("=", 1)
        require(name not in fields and name and value, "Invalid TRES")
        if name.startswith(key):
            require(name in (key, key+":a100") and value.isdigit(), "Bad GPU TRES")
        fields[name] = value
    counts = {int(fields[k]) for k in (key, key+":a100") if k in fields}
    if allow_cpu and not counts:
        require(fields.get("cpu","").isdigit() and int(fields["cpu"]) > 0, "Missing CPU or GPU TRES")
        return 0
    require(len(counts) == 1, "Missing or conflicting GPU TRES")
    return counts.pop()


def share(capture, user):
    line, = capture.lines()
    account, owner, limit, raw, outstanding = line.split("|")
    require(account == ACCOUNT and owner == user, "Wrong association")
    return tuple(gpu_amount(v, "gres/gpu") for v in (limit, raw, outstanding))


def personal_queue(capture, user):
    ids = []
    for line in capture.lines():
        jid, owner, account, phase = line.split("|")
        require(owner == user and account == ACCOUNT and jid.isdigit() and phase == "RUNNING",
                "Unexpected queued job")
        ids.append(jid)
    return tuple(ids)


def job(capture, original=0, *, require_alloc=False):
    # One selected scontrol record with fields requested by the fixture.
    line, = capture.lines()
    values = {}
    # Ignore unrelated multi-word fields, never infer a required field from absence.
    for name, value in re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=(\S*)", line):
        require(name not in values, "Duplicate controller key")
        values[name] = value
    def stamp(name):
        v = values[name]
        return 0 if v in {"Unknown", "N/A", "None"} else utc(v)
    uid = values["UserId"]
    require(re.fullmatch(r"[\w.-]+\(\d+\)", uid) and values["JobId"].isdigit(), "Identity")
    submit = stamp("SubmitTime")
    restart = int(values["Restarts"])
    require(submit > 0 and restart >= 0 and (not restart or 0 < original <= submit)
            and (restart or original in (0, submit)), "Missing original submission")
    gres = values["ReqTRES"]
    count = gpu_amount(gres, "gres/gpu", allow_cpu=True)
    if values.get("AllocTRES") not in (None, "", "(null)", "N/A"):
        require(gpu_amount(values["AllocTRES"], "gres/gpu", allow_cpu=True) == count,
                "GPU allocation mismatch")
    else:
        require(not require_alloc, "Missing allocation evidence")
    require(values.get("NumNodes") in ("1", "1-1"), "Expected exactly one node")
    return Job(values["JobId"], uid.split("(")[0], values["Account"], values["Partition"],
               values["JobName"], submit, restart, values["JobState"], stamp("StartTime"),
               stamp("EndTime"), duration(values["TimeLimit"]), stamp("EligibleTime"),
               stamp("Deadline"), original, count, 1)


def allocations(capture, identity, *, terminal=False):
    """Self-only sacct -D fixture columns specified in the review notes."""
    jid, user, account, partition, name, original = identity
    require(partition == GPU and account == ACCOUNT, "Wrong allocation scope")
    parents, batches = {}, {}
    for row in capture.lines():
        key, db, restart, owner, acct, part, label, submit, state, elapsed, start, end, tres = row.split("|")
        require(key in (jid, jid+".batch") and db.isdigit() and elapsed.isdigit(), "Foreign allocation")
        require(utc(end) - utc(start) == int(elapsed), "Bad elapsed")
        if key.endswith(".batch"):
            require(db not in batches and terminal and state == "COMPLETED"
                    and owner in ("",user) and acct in ("",account) and part in ("",partition)
                    and label in ("",name,"batch") and (not tres or gpu_amount(tres,"gres/gpu")==1),
                    "Unexpected batch")
            batches[db] = row
            continue
        require((owner, acct, part, label) == (user, account, partition, name) and
                utc(start) >= utc(submit) >= original and gpu_amount(tres,"gres/gpu") == 1,
                "Foreign allocation or resources")
        attempt = int(restart)
        require(attempt >= 0 and utc(submit) >= original and (attempt or utc(submit) == original)
                and state in ("REQUEUED", "COMPLETED")
                and parents.setdefault(attempt, row) == row, "Changed attempt")
    require(parents and set(parents) == set(range(len(parents))), "Incomplete allocation history")
    result = []
    previous_end = original
    for n in range(len(parents)):
        fields = parents[n].split("|")
        db, status = fields[1], fields[8]
        last = terminal and n == len(parents)-1
        require((status == "COMPLETED") == last and (db in batches) == last
                and db not in {a.db for a in result}, "Invalid DBIndex, batch or state")
        require(utc(fields[10]) >= previous_end, "Overlapping attempts")
        previous_end = utc(fields[11])
        if last:
            step = batches[db].split("|")
            require(step[2] in ("", str(n)) and (not step[7] or utc(step[7]) == utc(fields[7]))
                    and utc(fields[10]) <= utc(step[10]) <= previous_end
                    and utc(step[11]) <= previous_end + SKEW,
                    "Batch not part of this allocation")
        result.append(Attempt(n, db, int(fields[9]), last))
    require(len(batches) == int(terminal), "Unexpected step")
    return result


class Replay:
    """Guard protocol over supplied strings. Cancellation records intent only."""
    simulated = True

    def __init__(self, root, store, cpu, gpu):
        self.root, self.store = Path(root), store
        self.cpu, self.gpu, self.history = cpu, gpu, None
        self.original = job(gpu).submit
        self.cancelled = []

    def prior_records(self):
        return records(self.root)

    def lookup(self, jid):
        current = job(self.gpu, self.original)
        require(current.jid == jid, "Different job")
        return current

    def snapshot(self, identity):
        current = self.lookup(identity[0])
        require(current.identity() == identity, "Identity changed")
        history = [] if self.history is None else allocations(self.history, identity)
        try:
            claim = self.store.read("batch")
        except FileNotFoundError:
            claim = None
        return job(self.cpu), current, history, claim

    def cancel_if_same(self, identity):
        require(self.lookup(identity[0]).identity() == identity, "Cancellation mismatch")
        self.cancelled.append(identity)
