"""Self-only sacct -D decoder. Charge parents once, retain steps even on failure."""
from dataclasses import dataclass

from .guard import Attempt
from .policy import ACCOUNT, END_STATES, GPU, SKEW, require
from .replay import gpu_amount, utc

COLUMNS = ("JobID,DBIndex,Restarts,State,Start,End,ElapsedRaw,NodeList,ExitCode,Reason,"
           "AllocTRES,User,Account,Partition,JobName,Submit")
HISTORICAL = 11


@dataclass(frozen=True)
class Allocation:
    jid: str
    db: str
    restart: int
    state: str
    assigned: bool
    elapsed: int
    batch: str | None
    successful: bool
    stage: str
    unpriced: bool
    start: int
    end: int
    submit: int | None

    def attempt(self):
        require(self.assigned, "Unassigned parent has no GPU cost")
        return Attempt(self.restart, self.db, self.elapsed, self.batch is not None)


def interval(row):
    start, end = utc(row[4]), utc(row[5])
    require(row[6].isdigit() and end-start == int(row[6]), "Bad accounting interval")
    return start, end


def decode(capture, identity=None):
    """11-column redacted archives are evidence only. New reads require a bound identity."""
    parents, steps = {}, {}
    for line in capture.lines():
        row = line.split("|")
        require(len(row) == (HISTORICAL if identity is None else 16), "Incomplete accounting")
        jid, _, suffix = row[0].partition(".")
        db = row[1]
        require(jid.isdigit() and db.isdigit() and suffix in ("", "batch", "extern"),
                "Unexpected job or step")
        table, key = (steps, (db, suffix)) if suffix else (parents, db)
        require(table.setdefault(key, row) == row, "Conflicting record")
    require(parents and all(db in parents for db, _ in steps), "Missing parent")
    seen, result = set(), []
    for db, row in parents.items():
        jid, _, number, phase, start, end, elapsed, node, exit_code, _, tres = row[:11]
        phase = phase.split(" by ")[0]
        require(phase in END_STATES | {"REQUEUED"} and number.isdigit() and
                (jid, int(number)) not in seen, "Unsettled or duplicated attempt")
        seen.add((jid, int(number)))
        submit = None
        if identity is not None:
            owner, account, part, label, submitted = row[11:]
            submit = utc(submitted)
            require((jid, owner, account, part, label) == identity[:5]
                    and account == ACCOUNT and part == GPU and submit >= identity[-1]
                    and (int(number) > 0 or submit == identity[-1]), "Unbound parent")
        assigned = start not in ("None", "Unknown", "")
        if assigned:
            first, last = interval(row)
            require((submit is None or submit <= first) and gpu_amount(tres, "gres/gpu") == 1
                    and node not in ("None assigned", ""), "Bad assignment")
        else:
            require(not tres and elapsed == "0" and node == "None assigned"
                    and phase in {"CANCELLED", "DEADLINE", "REVOKED"}, "Unclear unassigned cost")
            first, last = 0, utc(end)
        for kind in ("batch", "extern"):
            step = steps.get((db, kind))
            if not step:
                continue
            a, b = interval(step)
            require(assigned and step[0] == jid+"."+kind and step[2] in ("", number)
                    and step[7] in ("", node) and first <= a <= last and b <= last+SKEW
                    and (not step[10] or gpu_amount(step[10],"gres/gpu") == 1), "Step mismatch")
            if identity is not None:
                require(all(not v or v == ref for v,ref in zip(step[11:14],row[11:14]))
                        and step[14] in ("", kind, row[14])
                        and (not step[15] or utc(step[15]) == submit), "Foreign step")
        batch = steps.get((db, "batch"))
        batch_state = batch[3].split(" by ")[0] if batch else None
        require(batch_state is None or batch_state in END_STATES, "Unsettled batch")
        success = bool(assigned and int(elapsed) > 0 and phase == batch_state == "COMPLETED"
                       and exit_code == batch[8] == "0:0")
        stage = ("unallocated" if not assigned else "batch" if batch else "no-batch-evidence")
        result.append(Allocation(jid, db, int(number), phase, assigned, int(elapsed), batch_state,
                                 success, stage, assigned and elapsed == "0", first, last, submit))
    result.sort(key=lambda x: (x.jid, x.restart))
    previous = {}
    for item in result:
        n, last_end = previous.get(item.jid, (0, 0))
        require(item.restart == n and (item.start or item.end) >= last_end, "Gap or overlap")
        previous[item.jid] = n+1, item.end
    return result


def completed(capture, identity):
    rows = decode(capture, identity)
    require(rows[-1].successful and all(r.state == "REQUEUED" and r.batch is None
            and r.assigned and not r.unpriced for r in rows[:-1]), "Not a clean completion")
    return [r.attempt() for r in rows]


def earlier(capture, identity, current):
    """Use only closed parents before this restart. Any previous batch stops retries."""
    if not current.restart:
        return []
    selected, known = [], {}
    for line in capture.lines():
        row = line.split("|")
        require(len(row) == 16 and row[0].split(".")[0] == current.jid, "Unexpected allocation")
        if "." not in row[0]:
            require(row[2].isdigit() and int(row[2]) <= current.restart, "Future attempt")
            require(known.setdefault(row[1], row) == row, "Conflicting DBIndex")
            if int(row[2]) < current.restart:
                selected.append(row)
            else:
                require(tuple([row[0]]+row[11:15]) == identity[:5] and utc(row[15]) == current.submit,
                        "Current attempt identity mismatch")
    for line in capture.lines():
        row = line.split("|")
        if "." in row[0]:
            require(row[1] in known and row[0] in (current.jid+".batch", current.jid+".extern"),
                    "Orphan allocation step")
    dbs = {r[1] for r in selected}
    matched = ["|".join(r) for r in selected]
    matched.extend(line for line in capture.lines() if "." in line.split("|")[0]
                   and line.split("|")[1] in dbs)
    from .replay import Response
    rows = decode(Response("\n".join(matched), capture.tz), identity)
    require(len(rows) == current.restart and rows[-1].end <= current.submit + SKEW
            and all(r.assigned and r.state == "REQUEUED"
            and r.batch is None for r in rows), "Unsettled history or earlier batch")
    return [r.attempt() for r in rows]


def historical_pairs(capture):
    """Join the separate parent and .batch tables in window-account.txt by DBIndex."""
    parents, steps, outcomes = {}, {}, {}
    for line in capture.text.splitlines():
        parts = line.split("|")
        if not parts[0].split(".")[0].isdigit() or len(parts) == 1:
            continue
        step = parts[0].endswith(".batch")
        table = steps if step else parents
        require(len(parts) == (9 if step else 13) and parts[1].isdigit()
                and table.setdefault(parts[1], parts) == parts, "Bad parent or step")
    require(capture.status == 0 and capture.tz == "UTC" and parents and steps.keys() <= parents.keys(),
            "Unknown historical source")
    for db, parent in parents.items():
        if parent[3] == "RUNNING" and parent[7] == "Unknown":
            require(db not in steps, "Unsettled step")
            continue
        require(db in steps and parent[3].split(" by ")[0] in END_STATES, "Missing terminal")
        step = steps[db]
        require(step[0] == parent[0]+".batch" and step[6] == parent[8] and
                utc(parent[6]) <= utc(step[4]) <= utc(parent[7])
                and utc(step[5]) <= utc(parent[7])+SKEW
                and utc(step[5])-utc(step[4]) == int(step[3])
                and utc(parent[7])-utc(parent[6]) == int(parent[5]), "Historical interval")
        outcomes[(parent[0], db)] = (parent[3] == step[2] == "COMPLETED"
                                     and parent[9] == step[7] == "0:0")
    return outcomes
