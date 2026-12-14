"""Read a pinned 490542f controller prefix, in memory. No budget actions."""

from dataclasses import dataclass, field
from hashlib import sha256
from math import isclose

from pilot06_analysis.common import BASE, E456, canonical, digest, hashed, number, parse
from .report import OLD_PLAN, OLD_SOURCE
from .transitions import Rejected, require


PILOT = "pilot-0.6B"
LIMIT = 19.50
EPS = 1e-9  # currency consistency, separate from the caller's margin resolution
TIME_EPS = 1e-6  # seconds, two Unix float clock readings
TASKS = dict(ifeval=541, math500=500, ifbench=300, gsm8k=1319, mmlu_redux=300)
DOMAINS = {"math": 1024, "if": 1024}


def numeric(value, *, positive=False):
    require(
        number(value) and (value > 0 if positive else value >= 0),
        "invalid or missing number",
    )
    return value


def same(x, y, reason):
    require(number(x) and number(y) and abs(x - y) <= EPS, reason)


def exactly(row, **fields):
    require(
        all(canonical(row[k]) == canonical(v) for k, v in fields.items()),
        "inconsistent fields or event order",
    )


def bound_inputs(pins, **data):
    require(
        isinstance(pins, dict)
        and pins.keys() == data.keys()
        and all(
            type(raw) is bytes
            and raw
            and hashed(pins[k])
            and sha256(raw).hexdigest() == pins[k]
            for k, raw in data.items()
        ),
        "missing or untrusted independent prefix",
    )
    raw = data["events"]
    require(raw.endswith(b"\n"), "incomplete event line")
    newline = b"\r\n" if b"\r" in raw else b"\n"
    lines = raw.split(newline)[:-1]
    require(
        raw.endswith(newline)
        and all(line and b"\r" not in line and b"\n" not in line for line in lines),
        "invalid JSONL framing",
    )
    return (
        [parse(line) for line in lines],
        parse(data["design"]),
        parse(data["freeze"]),
        parse(data["protocol"]),
    )


def check_anchor(anchor, pins, seed, decision, rows):
    """The caller must supply the pre-existing, independent trust root."""
    require(hashed(anchor), "missing independent inventory anchor")
    if decision is not None:
        require(
            type(decision) is dict and decision.keys() == {"spent_usd", "k4_s", "k1_s"},
            "incomplete same-clock evidence",
        )
    events = {row["event"]: row for row in rows}
    base = events["base_replayed"]
    source = events["independent_source"]
    identities = dict(
        input_sha256=events["armed"]["input_sha256"],
        base_snapshot_sha256=base["snapshot"]["sha256"],
        base_traces_sha256=base["traces_sha256"],
        s1_source_id=source["s1_source_id"],
        weights_sha256=source["weights_sha256"],
    )
    require(
        all(hashed(h) for h in identities.values())
        and source["s1_source_id"] != OLD_SOURCE,
        "missing or retired identity",
    )
    require(
        digest(dict(seed=seed, pins=pins, decision=decision, identities=identities))
        == anchor,
        "independent inventory mismatch",
    )


def check_design(design, freeze, plan, seed):
    n = plan["pairs"]
    require(
        type(n) is int and n in (2, 3) and type(seed) is int and 1 <= seed <= n,
        "wrong seed budget",
    )
    schedule = plan.get("schedule", "full")
    require(
        "schedule" not in plan or (schedule == "sparse" and n == 2),
        "unrecognized schedule",
    )
    steps = [0, 16, 144] if schedule == "sparse" else list(range(0, 145, 16))
    order = [[k, j] for j in range(1, n + 1) for k in (4, 1)]
    exactly(
        plan,
        pilot=PILOT,
        ks=[1, 4],
        seeds=list(range(1, n + 1)),
        eval_steps=steps,
        execution_order=[f"I1-k{k}-s{j}" for k, j in order],
        order_seed=20261213,
    )
    require(
        (plan["synthetic"] is True and plan["kind"] == "SYNTHETIC")
        or (plan["synthetic"] is False and plan["kind"] == "EXPERIMENT"),
        "wrong study label",
    )
    exactly(
        design,
        pilot=PILOT,
        pairs=n,
        schedule=schedule,
        order=order,
        order_seed=20261213,
        eval_steps=steps,
    )
    pid = digest({k: v for k, v in plan.items() if k != "protocol_id"})
    require(
        plan["protocol_id"] == pid
        and pid != OLD_PLAN
        and freeze == {"protocol_id": pid},
        "different freeze",
    )
    if not plan["synthetic"]:
        exactly(
            plan,
            steps=144,
            s1_steps=96,
            s1_seed=100,
            base_model_id=BASE,
            ifeval_protocol_id=E456,
        )
    names = {"S1", "I1-k4-s1", "I1-k1-s1", "eval"}
    require(
        plan["smoke"].keys() == names
        and all(hashed(v) for v in plan["smoke"].values())
        and len(set(plan["smoke"].values())) == 4,
        "invalid timing receipt inventory",
    )
    return n, steps


def check_meter(rows, design):
    meter = rows[0]["meter"]
    start = numeric(meter["started"], positive=True)
    hourly = numeric(meter["gpu_usd_h"], positive=True) + (
        numeric(meter["total_disk_gb"], positive=True)
        * numeric(meter["disk_usd_gb_month"], positive=True)
        / 672
    )
    same(hourly, design["hourly_with_disk_usd"], "inconsistent hourly rate")
    rho = hourly / 3600
    prior = numeric(meter["prior_usd"]) + numeric(meter["extra_usd"])
    require(
        meter["total_disk_gb"] == 240
        and meter["disk_usd_gb_month"] >= 0.10
        and meter["gpu_usd_h"] <= 0.60
        and meter["prior_usd"] >= 1.3293662187 - EPS,
        "wrong e535c meter",
    )
    previous = start
    for row in rows:
        exactly(row, pilot=PILOT)
        t = numeric(row["time_unix"])
        require(t >= previous, "clock moved backwards")
        require(
            isclose(numeric(row["elapsed_s"]), t - start, rel_tol=0, abs_tol=TIME_EPS),
            "inconsistent event time",
        )
        same(
            row["projected_spend_to_date_usd"],
            prior + (t - start) * rho,
            "inconsistent event meter",
        )
        previous = t
    return rho


@dataclass
class Cursor:
    rows: list
    close: float
    pos: int = 0
    attempts: set = field(default_factory=set)
    snapshots: set = field(default_factory=set)

    def take(self, event, **fields):
        require(self.pos < len(self.rows), "incomplete event prefix")
        row = self.rows[self.pos]
        self.pos += 1
        exactly(row, event=event, **fields)
        return row

    def exited(self, label):
        row = self.take("exited", label=label)
        return numeric(row["wall_s"], positive=True)

    def gap(self):
        return (
            self.rows[self.pos - 1]["time_unix"] - self.rows[self.pos - 2]["time_unix"]
        )

    def snapshot(self, row, label):
        snap = row["snapshot"]
        exactly(snap, name=f"snapshot-{label}.tar.gz", weights=False)
        require(
            hashed(snap["sha256"])
            and snap["sha256"] not in self.snapshots
            and type(snap["bytes"]) is int
            and snap["bytes"] > 0,
            "invalid snapshot receipt",
        )
        self.snapshots.add(snap["sha256"])

    def verified(self, label):
        row = self.take("verified_copy", label=label)
        proof = row["measurements"]
        exactly(proof, passed=True)
        attempt = proof["attempt_id"]
        require(
            hashed(attempt) and attempt not in self.attempts,
            "invalid or repeated training attempt",
        )
        self.attempts.add(attempt)
        self.snapshot(row, label)

    def admission(self, label, target=False):
        previous = self.rows[self.pos - 1]["projected_spend_to_date_usd"]
        row = self.take("admission", label=label)
        b = numeric(row["buffered_usd"], positive=True)
        r = numeric(row["remaining_plan_usd"], positive=True)
        p = row["projected_spend_to_date_usd"]
        require(
            row["allowed"] is (b <= LIMIT) and (target or row["allowed"]),
            "inconsistent admission or prior denial",
        )
        require(
            min(b, r) >= previous + self.close - EPS,
            "admission below previous spend and close reserve",
        )
        return previous, p, b, r


def check_training(row, plan, name, seconds):
    """The other clock, terminal.elapsed_seconds, is not in the events file."""
    t = row["timing"]
    exactly(t, steps=8)
    require(numeric(t["mixed_group_fraction"]) <= 1, "wrong smoke fraction")
    avg = numeric(t["mean_step_s"], positive=True)
    steps = t["step_seconds"]
    require(isinstance(steps, list) and len(steps) == 8, "incomplete timing steps")
    same(
        sum(numeric(x, positive=True) for x in steps) / 8,
        avg,
        "inconsistent smoke mean",
    )
    elapsed = numeric(row["elapsed_seconds"], positive=True)
    n = 96 if name == "S1" else 144
    floor = n * avg + max(0, elapsed - 8 * avg)
    require(
        numeric(seconds, positive=True) >= floor - TIME_EPS,
        "training below smoke extrapolation",
    )
    if not plan["synthetic"]:
        smoke = digest(
            dict(
                pilot=PILOT,
                kind="TIMING",
                synthetic=False,
                **{
                    k: plan[k]
                    for k in (
                        "environment",
                        "inputs_id",
                        "base_model_id",
                        "ifeval_protocol_id",
                    )
                },
            )
        )
        exactly(
            t,
            pilot=PILOT,
            kind="TIMING",
            synthetic=False,
            stage="S1" if name == "S1" else "I1",
            seed=100 if name == "S1" else 1,
            k=4 if name == "I1-k4-s1" else 1,
            protocol_id=smoke,
            model_id=BASE,
            ifeval_protocol_id=E456,
            s1_source_id=None,
        )
    return avg


def check_eval(row, durations):
    timing = row["timing"]
    exactly(timing, schema="pilot06-timing-v1")
    inside = 0
    loads = {}
    scaled = {}
    for section, sizes in (("tasks", TASKS), ("kl", DOMAINS), ("bank", DOMAINS)):
        samples = timing[section]
        require(samples.keys() == sizes.keys(), "missing timed task or domain")
        key = "eval" if section == "tasks" else section
        loads[section] = numeric(timing[key + "_load_seconds"])
        inside += loads[section]
        scaled[section] = {}
        for task, n in sizes.items():
            exactly(samples[task], n=16, full_n=n)
            sec = numeric(samples[task]["seconds"], positive=True)
            inside += sec
            scaled[section][task] = sec * n / 16
    total = max(
        numeric(row["elapsed_seconds"], positive=True),
        numeric(timing["total_seconds"], positive=True),
    )
    overhead = max(0, total - inside)
    load = loads["tasks"] + overhead
    full = load + sum(scaled["tasks"].values())
    expected = dict(
        full=full,
        base=full,
        middle=load + scaled["tasks"]["ifeval"] + scaled["tasks"]["math500"],
        bank=overhead + loads["bank"] + sum(scaled["bank"].values()),
        kl=loads["kl"] + sum(scaled["kl"].values()),
    )
    for field_name, value in expected.items():
        same(durations[field_name], value, "different timed evaluation forecast")


@dataclass
class Overhead:
    """Lower bounds for elapsed panels including KL. The split is not logged."""

    count: int
    middle: float
    full: float
    export: float

    def observe(self, step, wall):
        if step in (0, 144):
            self.full = max(self.full, wall)
        else:
            self.middle = max(self.middle, wall)

    def floor(self):
        return self.count * self.middle + self.full + self.export


def verify_selection(pre, design, rho, initial, hour_spend, disk_spend):
    """490542f rules.choose runs twice. The two choices need not coincide."""
    t = pre["durations_s"]
    exactly(t, middle_count=8, export=300, merge=240, close=9000, probe=400)
    transfer = numeric(pre["transfer_s"], positive=True)
    for record, latest in ((pre["forecast"], hour_spend), (design, disk_spend)):
        spent = numeric(record["already_counted_usd"])
        require(
            hour_spend - EPS <= spent <= latest + EPS, "inconsistent selection time"
        )
        same(record["hourly_with_disk_usd"], rho * 3600, "different forecast meter")
        same(record["selection_usd"], 17.50, "different selection ceiling")
        same(record["additional_s"], t["export"] + 90, "different binding allowance")
        choice = None
        for n, schedule, key, q in (
            (3, "full", "3", 8),
            (2, "full", "2", 8),
            (2, "sparse", "sparse_2", 1),
        ):
            close = max(9000, transfer * (15 + 36 * n) / 3 * 1.1)
            same(record["close_s_by_pairs"][str(n)], close, "wrong wrap-up reserve")
            shared = q * (t["middle"] + t["kl"]) + t["full"] + t["kl"] + t["export"]
            remaining = (
                initial
                + n * (t["i1_k4"] + t["i1_k1"] + 2 * shared)
                + close
                + t["export"]
                + 90
            )
            projected = record["projected_usd"][key]
            same(projected, spent + remaining * rho, "different selection forecast")
            if choice is None and projected <= 17.50:
                choice = (n, schedule)
        require(choice is not None, "no affordable frozen schedule")
        exactly(record, pilot=PILOT, pairs=choice[0], schedule=choice[1])


def preliminary(readings, rho, close, duration, remaining):
    """Both preliminary prices refer to the very same earlier meter sample."""
    previous, p, b, r = readings
    s = b - close - 1.25 * rho * duration
    require(previous - EPS <= s <= p + EPS, "preliminary admission clock mismatch")
    same(r, s + close + rho * remaining, "preliminary remaining total mismatch")


def initial(c, plan, design, rho):
    armed = c.take("armed")
    exactly(armed, revision="e535c")
    timings = {
        name: c.take("timing_only", name=name)
        for name in ("S1", "I1-k1-s1", "I1-k4-s1", "eval")
    }
    pre = c.take("pre_freeze")
    t = pre["durations_s"]
    n = plan["pairs"]
    reference = check_training(timings["S1"], plan, "S1", t["s1"])
    for k in (1, 4):
        name = f"I1-k{k}-s1"
        check_training(timings[name], plan, name, t[f"i1_k{k}"])
    check_eval(timings["eval"], t)
    disk = c.take("disk_after_smoke")
    require(
        armed["elapsed_s"] < 3600 and disk["elapsed_s"] >= 3600, "wrong timing window"
    )
    hour = armed["projected_spend_to_date_usd"] + rho * (3600 - armed["elapsed_s"])
    total = sum(
        t[key]
        for key in ("base", "s1", "merge", "bank", "full", "kl", "export", "probe")
    )
    verify_selection(pre, design, rho, total, hour, disk["projected_spend_to_date_usd"])
    floor = Overhead(
        len(plan["eval_steps"]) - 2,
        t["middle"] + t["kl"],
        t["full"] + t["kl"],
        t["export"],
    )
    lineage = dict(
        protocol_id=plan["protocol_id"],
        smoke=plan["smoke"],
        amendment="e535c",
        original_protocol_id=OLD_PLAN,
        kl_context=8192,
        max_new_tokens=2048,
        imported_timing_only=False,
        old_formal_work_imported=False,
    )
    frozen = c.take("frozen", pairs=n, eval_steps=plan["eval_steps"], **lineage)
    expected_gpu = {
        "A40": "NVIDIA A40",
        "RTX A5000": "NVIDIA RTX A5000",
        "RTX 3090": "NVIDIA GeForce RTX 3090",
    }
    require(frozen["gpu"] == expected_gpu[armed["gpu"]], "different timing device")
    # completed_s1 is still False at all three preliminary decisions.
    training = t["i1_k4"] + t["i1_k1"]
    remaining = total + n * (training + 2 * floor.floor())
    preliminary(
        c.admission("remeasure-base"), rho, c.close, t["base"] + t["export"], remaining
    )
    base = max(t["base"], c.exited("base"))
    receipt = c.take("base_replayed", passed=True, protocol_id=plan["protocol_id"])
    c.snapshot(receipt, "baseline")
    max_export = max(t["export"], c.gap())
    # After baseline validation, export may have risen. An extra second adds
    # 1.25 s to B but 1+2n s to R. Infer only this common forecast change.
    new = c.admission("new-S1")
    duration = total - t["base"] + 90
    remaining += base - t["base"]
    extra = ((new[3] - new[2]) / rho - (remaining - 1.25 * duration)) / (2 * n - 0.25)
    require(
        -EPS <= extra * rho and (extra + t["export"] - max_export) * rho <= EPS,
        "impossible baseline export duration",
    )
    extra = max(0, extra)
    floor.export += extra
    remaining += (2 * n + 1) * extra
    preliminary(new, rho, c.close, duration + extra, remaining)
    elapsed = c.exited("train-S1")
    first = c.take("first_eight")
    same(first["reference"], reference, "different timing reference")
    mean = numeric(first["s_per_step"], positive=True)
    scale = numeric(first["scale"], positive=True)
    require(8 * mean <= elapsed + TIME_EPS, "first eight exceed S1 training time")
    same(
        scale,
        mean / reference if mean > 1.25 * reference else 1,
        "wrong first-eight scaling",
    )
    durations = {k: numeric(t[f"i1_k{k}"], positive=True) * scale for k in (4, 1)}
    merge = c.exited("merge")
    c.exited("bind")
    c.take("independent_source", gpu=frozen["gpu"], **lineage)
    remaining += (
        max(0, elapsed - t["s1"])
        + max(0, merge - t["merge"])
        + n * (sum(durations.values()) - training)
    )
    preliminary(
        c.admission("bank-and-S1-panel"),
        rho,
        c.close,
        t["bank"] + floor.full + floor.export,
        remaining,
    )
    c.exited("bank")
    floor.observe(0, c.exited("S1-000"))
    c.verified("S1")
    previous = c.rows[c.pos - 1]["projected_spend_to_date_usd"]
    reforecast = c.take("reforecast")
    numeric(reforecast["all_remaining_usd"], positive=True)
    c.exited("probe")
    require(
        numeric(c.take("diagnostic_only")["mixed_fraction"]) <= 1,
        "wrong probe fraction",
    )
    # No estimator updates between this note (which still includes probe) and first k4.
    remaining = reforecast["all_remaining_usd"]
    fixed = (
        c.close / rho + numeric(t["probe"], positive=True) + n * sum(durations.values())
    )
    bounds = tuple(
        (remaining - spent - rho * fixed) / (2 * n)
        for spent in (reforecast["projected_spend_to_date_usd"], previous)
    )
    return durations, floor, bounds


def solve(readings, rho, close, durations, m, k, decision):
    """Solve only from contemporaneous estimates. P bounds S, never sets it."""
    prev, p, b, r = readings
    t4, t1 = durations[4], durations[1]
    d = rho * (t1 - t4)
    if decision is not None:
        # All three amounts are independently observed at the same admission clock.
        s = numeric(decision["spent_usd"])
        x = numeric(decision["k4_s"], positive=True) * rho
        y = numeric(decision["k1_s"], positive=True) * rho
        w = x + y
        same(y - x, d, "decision training difference disagrees")
        method = "forward"
    else:
        if k == 4:
            w = (r - b - 0.625 * d) / (m - 0.625)
        else:
            # A past k1 has m k1 and m-1 k4 left. Never publish it as a whole pair.
            require(m >= 2, "not a complete preceding suffix")
            w = (r - b + 0.125 * d) / (m - 1.125)
        x, y = (w - d) / 2, (w + d) / 2
        s = r - m * w - close + (x if k == 1 else 0)
        method = "recovered"
    require(
        x > 0 and y > 0 and prev - EPS <= s <= p + EPS,
        "decision outside event clock bounds",
    )
    same(s + close + 1.25 * (x if k == 4 else y), b, "buffered total mismatch")
    same(s + close + m * w - (x if k == 1 else 0), r, "remaining total mismatch")
    h = x - rho * t4
    same(h, y - rho * t1, "different shared overhead")
    return dict(
        method=method,
        S=s,
        P=p,
        B=b,
        R=r,
        m=m,
        C=close,
        W=w,
        k4=x,
        k1=y,
        common_s=h / rho,
        k4_train_s=t4,
        k1_train_s=t1,
        usd_per_s=rho,
        buffered_margin=LIMIT - s - close - 1.25 * w,
        unbuffered_margin=LIMIT - s - close - w,
    )


def audit(
    events, design, freeze, protocol, seed, pins, decision, usd_tolerance, anchor_sha256
):
    rows, design, freeze, plan = bound_inputs(
        pins, events=events, design=design, freeze=freeze, protocol=protocol
    )
    check_anchor(anchor_sha256, pins, seed, decision, rows)
    n, steps = check_design(design, freeze, plan, seed)
    rho = check_meter(rows, design)
    close = numeric(design["close_s_by_pairs"][str(n)], positive=True) * rho
    c = Cursor(rows, close)
    durations, floor, bounds = initial(c, plan, design, rho)
    common = floor.floor()
    for j in range(1, seed + 1):
        m = n - j + 1
        for k in (4, 1):
            target = j == seed
            name = f"I1-k{k}-s{j}"
            readings = c.admission(name, target)
            result = solve(
                readings, rho, close, durations, m, k, decision if target else None
            )
            require(
                (result["common_s"] - floor.floor()) * rho >= -EPS,
                "shared overhead below observed panel floor",
            )
            require(
                (result["common_s"] - common) * rho >= -EPS, "shared overhead decreased"
            )
            common = result["common_s"]
            if j == 1 and k == 4:
                require(
                    bounds[0] - EPS <= common * rho <= bounds[1] + EPS,
                    "inconsistent pre-probe forecast",
                )
            if target:
                require(c.pos == len(rows), "events past target admission")
                for a, z in zip(rows, rows[1:]):
                    if z["event"] in ("exited", "timing_only"):
                        wall = (
                            z["wall_s"]
                            if z["event"] == "exited"
                            else z["elapsed_seconds"]
                        )
                        require(
                            wall <= z["time_unix"] - a["time_unix"] + TIME_EPS,
                            "duration exceeds event interval",
                        )
                tol = max(EPS, numeric(usd_tolerance))
                # Conservative simultaneous absolute bounds for B, R and d.
                dw = 2.625 * tol / (m - 0.625)
                db = tol + 1.25 * (dw + tol) / 2
                du = tol + (m - 1) * dw
                require(
                    abs(result["buffered_margin"]) > db
                    and abs(result["unbuffered_margin"]) > du
                    and abs(LIMIT - result["B"]) > tol,
                    "rounding interval includes zero",
                )
                return dict(
                    status="OK",
                    seed=seed,
                    kind=plan["kind"],
                    allowed=rows[-1]["allowed"],
                    common_floor_s=floor.floor(),
                    **result,
                )
            train = c.exited("train-" + name)
            for step in steps[1:]:
                floor.observe(step, c.exited(f"{name}-{step:03d}"))
            c.verified(name)
            durations[k] = max(durations[k], train)


def verify_prefix(
    *,
    events=None,
    design=None,
    freeze=None,
    protocol=None,
    seed=None,
    pins=None,
    anchor_sha256=None,
    decision=None,
    usd_tolerance=1e-9,
):
    """Four independently pinned byte strings, with events ending at k4 seed j.

    anchor_sha256 binds pre-existing pins, identities, seed and optional decision.
    decision, if supplied, gives same-clock spent_usd and full arm k4_s and k1_s.
    Unknown inputs and ambiguous signs never produce a numerical estimate.
    """
    try:
        return audit(
            events,
            design,
            freeze,
            protocol,
            seed,
            pins,
            decision,
            usd_tolerance,
            anchor_sha256,
        )
    except Rejected as exc:
        return dict(status="UNKNOWN", reason=str(exc))
    except (
        ValueError,
        KeyError,
        ArithmeticError,
        TypeError,
        AttributeError,
        IndexError,
        RecursionError,
    ):
        return dict(status="UNKNOWN", reason="missing or malformed controller evidence")
