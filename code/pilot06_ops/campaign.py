"""Local orchestrator. All formal steps are synchronous and fail closed."""

from dataclasses import asdict
import json
import shutil
import time

from .budget import (
    PILOT,
    NO_START,
    HARD,
    Meter,
    can_start,
    design,
    extrapolate,
    guard,
    number,
    measured_selection,
    scheduled_steps,
    FULL_STEPS,
    SPARSE_STEPS,
)
from .bundle import digest, record
from .forecast import DISK, RESERVES, PRICES, REVISED_PRICES, forecast, screen
from .receipts import inspect_copy, read
from .transport import Pod
from .verify import verify_full
from .budget import CloseOut


def validate(config, now):
    if (
        config.get("pilot") != PILOT
        or config.get("gpu") not in ("A40", *REVISED_PRICES)
        or config.get("dedicated_disposable_pod") != config["pod_id"]
        or config.get("prepaid_only") is not True
        or config.get("automatic_refill") is not False
        or config.get("no_other_resources") is not True
        or config.get("network_volume") is not False
        or config.get("quote_verified") is not True
    ):
        raise ValueError("dedicated, quoted, disposable, pre-paid device required")
    meter = Meter(**config["meter"])
    revised = config["gpu"] in REVISED_PRICES
    if revised:
        if (
            meter.gpu_usd_h > REVISED_PRICES[config["gpu"]]
            or meter.prior_usd < 0.4091849167
            or meter.total_disk_gb != DISK
            or config.get("revision") != "e513"
        ):
            raise ValueError(
                "e513 requires eligible quote, exact disks and prior spend"
            )
    elif meter.gpu_usd_h > PRICES["A40"] or meter.rate > 0.626 or "revision" in config:
        raise ValueError("price or revision outside the reviewed A40 offer")
    balance = number(config["balance_at_start_usd"])
    if (
        meter.total_disk_gb < DISK
        or meter.disk_usd_gb_month < 0.10
        or balance + meter.prior_usd > HARD
        or balance + meter.prior_usd < NO_START
    ):
        raise ValueError(
            "verify volume, prior expenditure and available pre-paid balance"
        )
    if meter.started > now or now >= meter.started + 3600:
        raise ValueError("missing real billing start or smoke window elapsed")
    if revised:
        if min(screen(meter).values()) > 17:
            raise ValueError("even sparse calibration exceeds USD 17")
    elif (
        meter.cost(
            meter.started,
            3600
            * forecast(meter.gpu_usd_h, meter.total_disk_gb)["plans"]["2"]["hours"],
        )
        > 17
    ):
        raise ValueError("quoted four-cell reference cost exceeds USD 17")
    return meter


class Campaign:
    def __init__(self, pod, ledger, analysis, meter, *, clock=time):
        self.pod, self.ledger, self.analysis = pod, ledger, analysis
        self.meter, self.clock = meter, clock
        self.costs = {"unit": "USD", "by_attempt": {}}
        self.completed = []
        self.completed_s1 = False
        self.transfer_failed = False
        self.receipt = None
        self.dirty = False
        self.revised = getattr(pod, "gpu", None) in REVISED_PRICES

    def note(self, event, **fields):
        now = self.clock.time()
        item = dict(
            pilot=PILOT,
            time_unix=now,
            elapsed_s=now - self.meter.started,
            projected_spend_to_date_usd=self.meter.cost(now),
            event=event,
            **fields,
        )
        line = json.dumps(item, sort_keys=True, allow_nan=False)
        with (self.ledger / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    def smoke(self):
        end = self.meter.started + 3600

        def left():
            sec = int(end - self.clock.time())
            if sec < 1:
                raise TimeoutError("first-hour smoke did not finish")
            return sec

        self.pod.run("install", ["bash", "pilot06/install.sh"], left())
        self.pod.job(
            "prepare",
            [
                "prepare",
                "--data-dir",
                "../inputs/data",
                "--assets-dir",
                "../inputs/eval",
                "--pool-dir",
                "../inputs/pool",
            ],
            left(),
        )
        self.dirty = True
        self.pod.job("check", ["check"], left())
        measurements = {}
        for name, flags in (
            ("S1", ["S1"]),
            ("I1-k1-s1", ["I1", "--k", "1"]),
            ("I1-k4-s1", ["I1", "--k", "4"]),
            ("eval", ["eval"]),
        ):
            elapsed = self.pod.job(
                "smoke-" + name, ["smoke", "--stage", *flags], left()
            )
            duration = self.pod.read(f"smoke/{name}/timing.json")
            terminal = self.pod.read(f"smoke/{name}/terminal.json")
            if (
                terminal["status"] != "complete"
                or terminal["returncode"] != 0
                or terminal["kind"] != "TIMING"
                or terminal["pilot"] != PILOT
            ):
                raise ValueError("smoke failed")
            if name == "eval":
                evaluation = dict(
                    duration,
                    total_seconds=max(number(duration["total_seconds"]), elapsed),
                )
            else:
                measurements[name] = (
                    duration,
                    dict(
                        terminal,
                        elapsed_seconds=max(
                            elapsed, number(terminal["elapsed_seconds"])
                        ),
                    ),
                )
            self.note(
                "timing_only", name=name, timing=duration, elapsed_seconds=elapsed
            )
        start_copy = self.clock.time()
        self.transfer_failed = True
        snap = self.pod.export("timing", left(), weights=True)
        self.pod.renew(left())
        self.smoke_copy = verify_full(
            self.ledger, snap, self.analysis, "timing_only", [], self.costs, end
        )
        record(self.ledger / "timing-receipt.json", self.smoke_copy)
        self.transfer_failed = self.dirty = False
        copy_seconds = number(self.clock.time() - start_copy)
        left()
        self.est = extrapolate(measurements, evaluation, **RESERVES)

        def choose(now):
            return measured_selection(
                self.meter, now, self.est, copy_seconds, self.revised
            )

        forecast_at_hour, _ = choose(max(end, self.clock.time()))
        self.pairs = forecast_at_hour["pairs"]
        self.note("pre_freeze", forecast=forecast_at_hour, durations_s=asdict(self.est))
        if not self.pairs:
            return False
        # Wait only for the remainder of the mandatory hour. No human review or open lease.
        self.pod.set_deadline(self.meter.deadline(NO_START) - 180)
        self.pod.renew(max(1, end - self.clock.time()))
        while self.clock.time() < end:
            self.clock.sleep(max(0.01, end - self.clock.time()))
        fresh, selected = choose(self.clock.time())
        self.pairs = fresh["pairs"]
        if not self.pairs:
            return False
        self.est = selected
        self.steps = SPARSE_STEPS if fresh["schedule"] == "sparse" else FULL_STEPS
        order = design(self.pairs)
        self.note("disk_after_smoke", **self.pod.space(self.pairs))
        record(
            self.ledger / "design.json",
            dict(fresh, order=order, order_seed=20261213, eval_steps=self.steps),
        )
        args = ["freeze"]
        if self.revised:
            args.extend(["--schedule", fresh["schedule"]])
        self.pod.job("freeze", [*args, "--pairs", str(self.pairs)], 150)
        frozen = self.pod.read("protocol.json")
        if (
            frozen["execution_order"] != [f"I1-k{k}-s{s}" for k, s in order]
            or frozen["order_seed"] != 20261213
            or frozen["pairs"] != self.pairs
            or scheduled_steps(frozen) != self.steps
        ):
            raise ValueError("remote design did not match the measured selection")
        record(self.ledger / "freeze.json", dict(protocol_id=frozen["protocol_id"]))
        self.note("frozen", pairs=self.pairs, order=order, eval_steps=self.steps)
        return True

    def allowed(self, label, duration):
        now = self.clock.time()
        ok = can_start(self.meter, now, duration, self.est.close)
        self.note(
            "admission",
            label=label,
            allowed=ok,
            buffered_usd=self.meter.cost(now, 1.25 * duration + self.est.close),
            remaining_plan_usd=self.meter.cost(
                now, self.est.remaining(self.pairs, self.completed, self.completed_s1)
            ),
        )
        return ok

    def job(self, label, args, expected):
        timeout = guard(self.meter, self.clock.time(), expected, self.est.close)
        if label == "probe":
            timeout = min(timeout, 600)
        self.dirty = True
        duration = self.pod.job(label, args, timeout)
        self.note("exited", label=label, wall_s=duration)
        return duration

    def snapshot(self, label, new_attempt_at, final=False):
        start = self.clock.time()
        seconds = guard(self.meter, start, self.est.export, self.est.close)
        self.transfer_failed = True
        snap = self.pod.export(label, seconds)
        self.pod.renew(420)
        attempt, path, analyze = inspect_copy(
            snap, self.ledger, self.analysis, label, self.costs, final
        )
        self.costs["by_attempt"][attempt] = (
            self.meter.cost(self.clock.time()) - new_attempt_at
        )
        record(path, self.costs)
        report = analyze()
        self.est = self.est.update(export=self.clock.time() - start)
        self.note("verified_copy", label=label, snapshot=snap, measurements=report)
        self.transfer_failed = self.dirty = False
        return report["passed"]

    def measure(self, name, flags, step):
        phase = name + f"-{step:03d}"
        args = ["evaluate", "--stage", *flags]
        if step:
            args.extend(["--step", str(step)])
        cost = self.est.full if step in (0, 144) else self.est.middle
        elapsed = self.job(phase, args, cost + self.est.kl)
        # Keep observed startup and command overhead, including replay and input verification.
        kl = number(
            self.pod.read(f"eval/{name}/{step:03d}/kl.exit.json")["elapsed_seconds"]
        )
        key = "full" if step in (0, 144) else "middle"
        self.est = self.est.update(kl=kl, **{key: max(0.01, elapsed - kl)})

    def formal(self):
        if not self.allowed("base+S1", self.est.initial()):
            return "budget_before_s1"
        begin = self.meter.cost(self.clock.time())
        base_s = self.job("base", ["evaluate", "--stage", "base"], self.est.base)
        protocol_id = self.pod.read("protocol.json")["protocol_id"]
        self.costs["by_attempt"][protocol_id] = (
            self.meter.cost(self.clock.time()) - begin
        )
        begin = self.meter.cost(self.clock.time())
        s1 = self.job("train-S1", ["train", "--stage", "S1"], self.est.s1)
        merge = self.job("merge", ["merge"], self.est.merge)
        bank = self.job("bank", ["bank"], self.est.bank)
        self.est = self.est.update(base=base_s, s1=s1, merge=merge, bank=bank)
        self.measure("S1", ["S1"], 0)
        if not self.snapshot("S1", begin):
            return "s1_gain_below_28"
        self.completed_s1 = True
        self.note(
            "reforecast",
            all_remaining_usd=self.meter.cost(
                self.clock.time(),
                self.est.remaining(self.pairs, [], True) + self.est.probe,
            ),
        )
        if not can_start(
            self.meter,
            self.clock.time(),
            self.est.probe + self.est.arm(design(self.pairs)[0][0]),
            self.est.close,
        ):
            return "budget_before_probe"
        self.job("probe", ["probe"], self.est.probe)
        probed = self.pod.read("probe/summary.json")
        if (probed["kind"], probed["seed"], probed["n"], probed["generations"]) != (
            "DIAGNOSTIC",
            42,
            8,
            8,
        ):
            raise ValueError("incorrect probe")
        self.note("diagnostic_only", mixed_fraction=probed["mixed_group_fraction"])
        for k, seed in design(self.pairs):
            label = f"I1-k{k}-s{seed}"
            if not self.allowed(label, self.est.arm(k)):
                return "budget_before_" + label
            begin = self.meter.cost(self.clock.time())
            flags = ["I1", "--k", str(k), "--seed", str(seed)]
            key = f"i1_k{k}"
            actual = self.job(
                "train-" + label, ["train", "--stage", *flags], getattr(self.est, key)
            )
            self.est = self.est.update(**{key: actual})
            for step in self.steps[1:]:
                self.measure(label, flags, step)
            self.snapshot(label, begin, final=len(self.completed) + 1 == self.pairs * 2)
            self.completed.append((k, seed))
        return "complete"

    def execute(self, bundle, config):
        result = "interrupted"
        try:
            self.pod.arm(bundle, self.meter.started + 3780)
            self.note(
                "armed",
                input_sha256=digest(bundle),
                meter=asdict(self.meter),
                gpu=config["gpu"],
                revision=config.get("revision", "original"),
            )
            try:
                result = self.formal() if self.smoke() else "minimum_exceeds_17"
            except CloseOut:
                result = "budget_during_run"
            return result
        finally:
            if self.pod.armed:
                try:
                    self.note("closing", result=result, completed=self.completed)
                    if (
                        self.dirty
                        and not self.transfer_failed
                        and result == "interrupted"
                    ):
                        self.pod.set_deadline(self.meter.deadline(NO_START) - 180)
                        seconds = min(
                            450,
                            int(
                                self.meter.deadline(NO_START) - self.clock.time() - 300
                            ),
                        )
                        if seconds > 0:
                            self.note(
                                "partial_copy",
                                snapshot=self.pod.export("partial", seconds),
                            )
                    if result == "minimum_exceeds_17":
                        self.receipt = self.smoke_copy
                    elif result != "interrupted" and not self.transfer_failed:
                        latest = self.meter.deadline(
                            min(
                                NO_START,
                                config["balance_at_start_usd"] + self.meter.prior_usd,
                            )
                        )
                        self.pod.set_deadline(latest - 180)
                        seconds = min(
                            int(1.5 * self.est.close),
                            int(latest - self.clock.time() - 300),
                        )
                        if seconds <= 0:
                            raise RuntimeError("stop GPU, preserve volume")
                        deadline = self.clock.time() + seconds
                        final = self.pod.export("final", seconds, weights=True)
                        record(
                            self.ledger / "full-transfer.json",
                            dict(final, release_verified=False),
                        )
                        self.pod.renew(max(1, deadline - self.clock.time()))
                        try:
                            final = verify_full(
                                self.ledger,
                                final,
                                self.analysis,
                                result,
                                self.completed,
                                self.costs,
                                deadline,
                            )
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            record(
                                self.ledger / "full-receipt.json",
                                dict(
                                    final,
                                    release_verified=False,
                                    reason=type(exc).__name__,
                                    outcome=result,
                                    preserve_volume=True,
                                ),
                            )
                            self.note("preserve_volume", reason=type(exc).__name__)
                            if result != "budget_during_run":
                                raise
                            final = None
                        if final is not None:
                            record(self.ledger / "full-receipt.json", final)
                            self.receipt = final
                finally:
                    action = self.pod.close(self.receipt)
                    self.note("request_sent_verify_console", action=action)


def run(config_file, bundle, analysis, output):
    config = read(config_file)
    meter = validate(config, time.time())
    if (
        digest(bundle) != config["bundle_sha256"]
        or not (analysis / "pilot06_analysis/__main__.py").is_file()
    ):
        raise ValueError("check private package and analysis path")
    output.mkdir(exist_ok=False)
    if shutil.disk_usage(output).free < 100_000_000_000:
        raise RuntimeError(
            "allow at least 100 GB for local receipts and the weights archive"
        )
    return Campaign(Pod(config, output), output, analysis, meter).execute(
        bundle, config
    )
