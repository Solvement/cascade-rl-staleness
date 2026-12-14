"""Conditional forecasts. These are workload proxies, never measurements on a rented card."""

from dataclasses import asdict
from .budget import Estimate, Meter, TASKS, INTERMEDIATE, PILOT, SELECTION

PRICES = {"A40": 0.59, "L40S": 1.09, "A100-PCIe": 2.09, "A100-SXM": 2.19}
DISK = 240  # 60 GB container and 180 GB pod volume
RESERVES = dict(export_s=300, close_s=9000, merge_s=240, probe_s=400)

# e513 pre-screen uses the A40 measurements at 1.0x, including the first
# hour and the 9,000 s final transfer reserve. Never assume a speed-up.
# Full calibration archive SHA-256:
# 09641b4583d2c266bc7474205e0981798b6852692f6312d63c536514c213b807
REVISED_PRICES = {"RTX A5000": 0.27, "RTX 3090": 0.50}
A40_TWO_PAIR_HOURS = {"full": 36.14415960998724, "sparse": 23.362586182259136}


def screen(meter):
    return {
        schedule: meter.cost(meter.started, hours * 3600)
        for schedule, hours in A40_TWO_PAIR_HOURS.items()
    }


def proxy(factor=1.0):
    # A100/1.7B reference timings for S1, greedy evaluation and filtering only.
    # Per-answer throughput for KL is unknown. Reserve 300 s per dual panel.
    step = 6963.928 / 96
    item = 141.84 / 541
    full = 100 + factor * sum(TASKS.values()) * item
    middle = 100 + factor * sum(TASKS[t] for t in INTERMEDIATE) * item
    arm = 120 + factor * 144 * step
    return Estimate(
        120 + factor * 96 * step,
        arm,
        arm,
        full,
        middle,
        100 + factor * 2048 * (4829 / 27788),
        100 + 200 * factor,
        full,
        RESERVES["merge_s"],
        RESERVES["export_s"],
        RESERVES["close_s"],
        RESERVES["probe_s"],
    )


def forecast(price, disk=DISK, factor=1.0, prior=0.0, extra=0.0):
    meter = Meter(1, price, disk, prior, extra)
    estimate = proxy(factor)
    plans = {}
    for n in (3, 2):
        seconds = 3600 + estimate.remaining(n)
        cost = meter.cost(1, seconds)
        plans[str(n)] = dict(
            hours=seconds / 3600, usd=cost, headroom_to_17=SELECTION - cost
        )
    return dict(hourly_usd=meter.rate, plans=plans, proxy_seconds=asdict(estimate))


def table():
    return dict(
        pilot=PILOT,
        kind="CONDITIONAL_NOT_MEASURED",
        total_disk_gb=DISK,
        assumptions="same time reference for each device; not a benchmark",
        rates={
            gpu: {str(f): forecast(rate, factor=f) for f in (0.75, 1.0, 1.25)}
            for gpu, rate in PRICES.items()
        },
    )
