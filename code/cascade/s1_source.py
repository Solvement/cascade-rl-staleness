"""Shared terminal validation. Historical 1.7B source sealing is private."""
from datetime import datetime, timezone
import re


def require(ok, message):
    if not ok:
        raise ValueError(f"Invalid S1 source: {message}")


def terminal(raw, job, started, ended, restarts):
    """TZ=UTC sacct -D -nP -j ID -o JobID,DBIndex,State,ExitCode,Start,End."""
    def nanos(value):
        require(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?",
                             value), "invalid accounting time")
        stamp = datetime.fromisoformat(value).replace(tzinfo=timezone.utc)
        return int(stamp.replace(microsecond=0).timestamp())*10**9 + stamp.microsecond*1000

    parents, steps = {}, []
    for line in raw.splitlines():
        jid, db, state, rc, start, end = line.split("|")
        require(jid in (job, job+".batch", job+".extern") and re.fullmatch("[0-9]+:[0-9]+", rc)
                and (re.fullmatch("[1-9][0-9]*", db) or (not db and jid != job)), "unknown allocation")
        start, end = nanos(start), nanos(end)
        require(start <= end, "negative duration")
        if jid == job:
            require(db not in parents, "duplicate allocation")
            parents[db] = (state, rc, start, end)
        else:
            steps.append((jid, db, state, rc, start, end))
    ordered = sorted(parents, key=lambda i: parents[i][2])
    require(len(ordered) == restarts+1 and all(
        parents[a][0] == "REQUEUED" and parents[a][2] < parents[b][2]
        and parents[a][3] <= parents[b][2] for a,b in zip(ordered, ordered[1:])),
        "ambiguous chronology or restart count")
    final = ordered[-1]
    state, rc, start, end = parents[final]
    def outcome(jid):
        return dict(job_id=jid, state="COMPLETED", exit_code="0:0")
    def contains_process(start, end):
        return start < end and start <= started < ended < end+10**9
    require((state, rc) == ("COMPLETED", "0:0") and contains_process(start, end),
            "one completed parent required")
    seen = set()
    for jid, db, state, rc, start, end in steps:
        matches = [pid for pid, (_, _, first, last) in parents.items()
                   if (not db or pid == db) and first <= start <= last and end <= last+2*10**9]
        require(len(matches) == 1, "ambiguous step owner")
        owner, = matches
        require((jid, owner) not in seen and (state, rc) == ("COMPLETED", "0:0"), "step or exit")
        seen.add((jid, owner))
        if jid == job+".batch":
            require(owner == final and contains_process(start,end), "unexpected batch or application time")
    require((job+".batch", final) in seen, "missing batch")
    return outcome(job), outcome(job+".batch")


def seal(run, model_id):
    """Release boundary for the legacy 1.7B source, unrelated to the 0.6B merge."""
    raise ValueError("Private replacement evidence cannot be sealed in this distribution")


def verify_source(report, model):
    """The private seal is mandatory for this path. Never accept substitute evidence."""
    raise ValueError("Private replacement evidence cannot be verified in this distribution")
