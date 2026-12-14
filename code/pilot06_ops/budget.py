"""Wall-clock budget for one pre-paid Pod. Prices are USD, times are seconds."""

from dataclasses import dataclass, replace
from math import ceil, isfinite
import random

PILOT = "pilot-0.6B"
TASKS = {
    "ifeval": 541,
    "math500": 500,
    "ifbench": 300,
    "gsm8k": 1319,
    "mmlu_redux": 300,
}
INTERMEDIATE = ("ifeval", "math500")
SELECTION, NO_START, HARD = 17, 18, 20
# Charge at least the cost of a 28-day month. Count stopped storage separately.
MONTH = 28 * 24
FULL_STEPS = tuple(range(0, 145, 16))
SPARSE_STEPS = (0, 16, 144)


def scheduled_steps(plan):
    """The original full protocol has no schedule tag. A shortened one needs both pins."""
    design(plan["pairs"])
    if "schedule" not in plan:
        steps = FULL_STEPS
    elif plan["schedule"] == "sparse" and plan["pairs"] == 2:
        steps = SPARSE_STEPS
    else:
        raise ValueError("invalid schedule or seed count")
    if plan.get("eval_steps") != list(steps) or any(
        type(x) is not int for x in plan["eval_steps"]
    ):
        raise ValueError("evaluation steps differ from declared schedule")
    return steps


def number(value, zero=False):
    if (
        type(value) not in (int, float)
        or not isfinite(value)
        or value < 0
        or (not zero and value == 0)
    ):
        raise ValueError("expected a finite duration or price")
    return value


@dataclass(frozen=True)
class Meter:
    started: float
    gpu_usd_h: float
    total_disk_gb: int
    prior_usd: float
    extra_usd: float
    disk_usd_gb_month: float = 0.10

    def __post_init__(self):
        for v in (
            self.started,
            self.gpu_usd_h,
            self.total_disk_gb,
            self.disk_usd_gb_month,
        ):
            number(v)
        for v in (self.prior_usd, self.extra_usd):
            number(v, zero=True)

    @property
    def rate(self):
        return self.gpu_usd_h + self.total_disk_gb * self.disk_usd_gb_month / MONTH

    def cost(self, now, more=0):
        elapsed = number(now - self.started, zero=True) + number(more, zero=True)
        return self.prior_usd + self.extra_usd + self.rate * elapsed / 3600

    def deadline(self, limit):
        return (
            self.started + (limit - self.prior_usd - self.extra_usd) * 3600 / self.rate
        )


@dataclass(frozen=True)
class Estimate:
    s1: float
    i1_k1: float
    i1_k4: float
    full: float
    middle: float
    bank: float
    kl: float
    base: float
    merge: float
    export: float
    close: float
    probe: float = 0
    middle_count: int = 8

    def __post_init__(self):
        for name, value in vars(self).items():
            number(value, zero=(name == "probe"))
        if type(self.middle_count) is not int or self.middle_count not in (1, 8):
            raise ValueError("unknown number of intermediate panels")

    def initial(self):
        return (
            self.base
            + self.s1
            + self.merge
            + self.bank
            + self.full
            + self.kl
            + self.export
            + self.probe
        )

    def arm(self, k):
        if k not in (1, 4):
            raise ValueError("pilot arms are 1 and 4")
        # The shared S1 panel at step 0 is already included in initial().
        return (
            (self.i1_k1 if k == 1 else self.i1_k4)
            + self.middle_count * self.middle
            + self.full
            + (self.middle_count + 1) * self.kl
            + self.export
        )

    def remaining(self, pairs, completed=(), after_s1=False):
        if self.middle_count == 1 and pairs != 2:
            raise ValueError("sparse schedule only for two pairs")
        cells = design(pairs)
        if list(completed) != cells[: len(completed)] or (completed and not after_s1):
            raise ValueError("expected a prefix of the precommitted paired design")
        rest = sum(self.arm(k) for k, _ in cells[len(completed) :])
        return (0 if after_s1 else self.initial()) + rest + self.close

    def update(self, **observed):
        # Never extrapolate faster than the smoke measurement from one short real panel.
        return replace(
            self, **{k: max(getattr(self, k), number(v)) for k, v in observed.items()}
        )


def design(pairs):
    if type(pairs) is not int or pairs not in (2, 3):
        raise ValueError("require paired seeds 1,2 or 1,2,3")
    rng = random.Random(20261213)
    return [
        (k, seed) for seed in range(1, pairs + 1) for k in rng.choice([[1, 4], [4, 1]])
    ]


def can_start(meter, now, predicted_s, close_s):
    return (
        meter.cost(now) < NO_START
        and meter.cost(now, 1.25 * number(predicted_s) + number(close_s)) <= NO_START
    )


def select(meter, now, estimate):
    forecast = {n: meter.cost(now, estimate.remaining(n)) for n in (3, 2)}
    choice = next((n for n in (3, 2) if forecast[n] <= SELECTION), None)
    return dict(
        pilot=PILOT,
        pairs=choice,
        projected_usd={str(n): v for n, v in forecast.items()},
        already_counted_usd=meter.cost(now),
        hourly_with_disk_usd=meter.rate,
    )


def measured_selection(meter, now, estimate, transfer_s, revised):
    """Choose only on measured cost, before scoring. Checkpoint counts never shrink."""
    number(transfer_s)
    choices = {
        n: estimate.update(close=transfer_s * (15 + 36 * n) / 3 * 1.1) for n in (3, 2)
    }
    projected = {
        str(n): meter.cost(now, est.remaining(n)) for n, est in choices.items()
    }
    lookup = [(3, "full", choices[3]), (2, "full", choices[2])]
    if revised:
        reduced = replace(choices[2], middle_count=1)
        projected["sparse_2"] = meter.cost(now, reduced.remaining(2))
        lookup.append((2, "sparse", reduced))
    decision = dict(
        pilot=PILOT,
        pairs=None,
        schedule=None,
        projected_usd=projected,
        already_counted_usd=meter.cost(now),
        hourly_with_disk_usd=meter.rate,
        close_s_by_pairs={str(n): est.close for n, est in choices.items()},
    )
    for n, schedule, est in lookup:
        if projected[str(n) if schedule == "full" else "sparse_2"] <= SELECTION:
            decision.update(pairs=n, schedule=schedule)
            return decision, est
    return decision, None


def extrapolate(smoke, eval_time, *, export_s, close_s, merge_s, probe_s=0):
    if eval_time.get("schema") != "pilot06-timing-v1":
        raise ValueError("wrong timing schema")

    def train(key, n):
        timing, terminal = smoke[key]
        if (
            timing["steps"] != 8
            or terminal["status"] != "complete"
            or terminal["returncode"] != 0
            or not 0 <= number(timing["mixed_group_fraction"], True) <= 1
        ):
            raise ValueError("incomplete training smoke")
        sec = number(timing["mean_step_s"])
        overhead = max(0, number(terminal["elapsed_seconds"]) - sec * timing["steps"])
        return n * sec + overhead

    def scale(items, expected):
        seconds = 0.0
        for key, count in expected.items():
            sample = items[key]
            if sample["n"] != 16 or sample["full_n"] != count:
                raise ValueError(f"unexpected sample size for {key}")
            seconds += number(sample["seconds"]) * count / sample["n"]
        return seconds

    # Add time outside the timed blocks once per stand-alone invocation.
    inside = sum(
        number(eval_time[k + "_load_seconds"], True) for k in ("eval", "bank", "kl")
    )
    inside += sum(
        number(entry["seconds"])
        for key in ("tasks", "bank", "kl")
        for entry in eval_time[key].values()
    )
    overhead = max(0, number(eval_time["total_seconds"]) - inside)
    load = number(eval_time["eval_load_seconds"], True) + overhead
    domains = dict(math=1024, **{"if": 1024})
    full = load + scale(eval_time["tasks"], TASKS)
    middle = load + scale(eval_time["tasks"], {k: TASKS[k] for k in INTERMEDIATE})
    bank = (
        overhead
        + number(eval_time["bank_load_seconds"], True)
        + scale(eval_time["bank"], domains)
    )
    kl = number(eval_time["kl_load_seconds"], True) + scale(eval_time["kl"], domains)
    return Estimate(
        train("S1", 96),
        train("I1-k1-s1", 144),
        train("I1-k4-s1", 144),
        full,
        middle,
        bank,
        kl,
        full,
        merge_s,
        export_s,
        close_s,
        probe_s,
    )


class CloseOut(RuntimeError):
    """Finish archiving without another training or evaluation command."""


def guard(meter, now, predicted_s, reserve_s):
    """A runtime timeout can tighten, never extend, the campaign deadline."""
    number(predicted_s)
    number(reserve_s)
    if (
        meter.cost(now) >= NO_START
        or meter.cost(now, predicted_s + reserve_s) > NO_START
    ):
        raise CloseOut("do not start: USD 18 working line, including close-out reserve")
    # Round the cost boundary down, not up.
    timeout = min(
        ceil(predicted_s * 1.5), int(meter.deadline(NO_START) - now - reserve_s)
    )
    if timeout <= 0:
        raise CloseOut("no time left before close-out")
    return timeout
