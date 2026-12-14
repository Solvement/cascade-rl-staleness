"""Alternate last-slot driver. Uses the existing serial transport, gate and closeout."""

import json
import shutil
import sys
import time
from pilot06_ops.budget import (
    number,
    design,
    guard,
    extrapolate,
    scheduled_steps,
    SPARSE_STEPS,
    FULL_STEPS,
)
from pilot06_ops.bundle import digest, record
from pilot06_ops.receipts import read, check_selection
from pilot06_ops.transport import PY, Pod, ROOT, shell
from pilot06_ops.forecast import RESERVES
from pilot06_ops.verify import verify_full, inventory, stream
from pilot06_recovery.controller import AfterMerge
from pilot06_fresh.controller import FreshPod, check_limit
from pilot06_fresh.criteria import check
from pilot06_fresh import AUDIT, OLD_SOURCE, OLD_COUNTS
from . import LIMIT, MODELS, BIND, RETIRED
from .stage import verify_plan, DEVICES, lineage
from .rules import validate, choose, adjusted


class TierPod(FreshPod):
    def arm(self, bundle, latest):
        Pod.arm(self, bundle, min(latest, self.stop_before))

    def job(self, label, args, seconds):
        if args[0] in ("smoke", "freeze"):
            return Pod.job(self, label, args, seconds)
        if args == ["bind"]:
            elapsed = self.run(label, [PY, "-m", "pilot06_tier.stage"], seconds)
            check(
                not self.command(
                    "nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits"
                ).strip(),
                "GPU still occupied",
            )
            return elapsed
        check(args[0] != "import-timing", "no history on a new card")
        return super().job(label, args, seconds)


def check_devices(root, model):
    from pilot06_analysis.common import device

    seen = []
    for label in DEVICES:
        row = read(root / "evidence/smoke" / (label + "-device.json"))
        device(row)
        check(row["name"] == MODELS[model][0], "unexpected timing card")
        seen.append(row)
    check(all(r == seen[0] for r in seen), "device changed during timing")
    return seen[0]


def replay_base(ledger, snap, plan, device_row, deadline):
    from pilot06_analysis.common import identity
    from pilot06_analysis.report import Archive
    from pilot06_analysis.panels import FULL
    from pilot06_fresh.criteria import compare

    path = ledger / "snapshot-baseline.tar.gz"
    check(
        snap["name"] == path.name
        and snap["weights"] is False
        and digest(path) == snap["sha256"]
        and path.stat().st_size == snap["bytes"],
        "incomplete baseline transfer",
    )
    dest = ledger / "verified-baseline"
    inventory(dest, stream(path, dest, deadline), "eval/base/000")
    check_selection(ledger, read(dest / "protocol.json"))
    audit = Archive(dest, False, {})
    p = audit.plan
    check(
        p == plan
        and read(dest / "evidence/eval/base/000/panel-device.json") == device_row
        and not any(
            (dest / name).exists()
            for name in ("runs", "bank", "merged", "probe", "evidence/runs")
        )
        and {f.name for f in (dest / "eval").iterdir()} == {"base"}
        and {f.name for f in (dest / "evidence/eval").iterdir()} == {"base"},
        "baseline stage changed",
    )
    ident = identity(p, "base", None, None, p["base_model_id"], None, p["protocol_id"])
    audit.runs["base"] = dict(evaluations=[])
    panel = audit.evaluate("base", ident, 0)
    check(
        not audit.issues
        and audit.runs["base"]["evaluations"][0]["verified"] is True
        and {k: len(v) for k, v in panel.scores.items()} == FULL
        and sum(FULL.values()) == 2960,
        "base panel verification failed",
    )
    return dict(
        compare(panel.counts), protocol_id=p["protocol_id"], traces_sha256=panel.trace
    )


class Alternate(AfterMerge):
    # Campaign.execute uses the old result as its private timing-only close signal.
    # Correct its public label in both the events file and the return value.
    @staticmethod
    def reason(value):
        return "minimum_exceeds_17.50" if value == "minimum_exceeds_17" else value

    def note(self, event, **fields):
        if "result" in fields:
            fields["result"] = self.reason(fields["result"])
        super().note(event, **fields)

    def execute(self, bundle, config):
        return self.reason(super().execute(bundle, config))

    def smoke(self):
        end = self.meter.started + 3600

        def left():
            seconds = int(end - self.clock.time())
            if seconds < 1:
                raise TimeoutError("billable timing hour elapsed")
            return seconds

        pod = self.pod
        pod.run("install", ["bash", "pilot06/install.sh"], left())
        pod.job(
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
        pod.job("check", ["check"], left())
        raw, timings = {}, {}
        for name, flags in (
            ("S1", ["S1"]),
            ("I1-k1-s1", ["I1", "--k", "1"]),
            ("I1-k4-s1", ["I1", "--k", "4"]),
            ("eval", ["eval"]),
        ):
            elapsed = pod.job("smoke-" + name, ["smoke", "--stage", *flags], left())
            timing = pod.read(f"smoke/{name}/timing.json")
            term = pod.read(f"smoke/{name}/terminal.json")
            raw[name] = (timing, term)
            check(
                term["kind"] == "TIMING"
                and term["pilot"] == "pilot-0.6B"
                and term["returncode"] == 0
                and term["status"] == "complete",
                "incomplete measurement",
            )
            if name == "eval":
                panel = dict(
                    timing, total_seconds=max(elapsed, number(timing["total_seconds"]))
                )
            else:
                timings[name] = (
                    timing,
                    dict(
                        term,
                        elapsed_seconds=max(elapsed, number(term["elapsed_seconds"])),
                    ),
                )
            self.note("timing_only", name=name, timing=timing, elapsed_seconds=elapsed)
        start = self.clock.time()
        self.transfer_failed = True
        snap = pod.export("timing", left(), weights=True)
        pod.renew(left())
        check(
            snap["name"] == "snapshot-timing.tar.gz"
            and digest(self.ledger / snap["name"]) == snap["sha256"],
            "bad timing export",
        )
        self.smoke_copy = verify_full(
            self.ledger, snap, self.analysis, "timing_only", [], self.costs, end
        )
        local = self.ledger / "verified-snapshot-timing"
        self.device = check_devices(local, pod.gpu)
        for name in (*timings, "eval"):
            check(
                (
                    read(local / f"smoke/{name}/timing.json"),
                    read(local / f"smoke/{name}/terminal.json"),
                )
                == raw[name],
                "timing receipt changed",
            )
        record(self.ledger / "timing-receipt.json", self.smoke_copy)
        self.dirty = self.transfer_failed = False
        transfer = number(self.clock.time() - start)
        left()
        self.smoke_mean = timings["S1"][0]["mean_step_s"]
        est = extrapolate(timings, panel, **RESERVES)
        estimate, _ = choose(self.meter, end, est, transfer)
        self.note(
            "pre_freeze", forecast=estimate, durations_s=vars(est), transfer_s=transfer
        )
        if not estimate["pairs"]:
            return False
        pod.set_deadline(self.meter.deadline(LIMIT) - 180)
        pod.renew(max(1, end - self.clock.time()))
        while self.clock.time() < end:
            self.clock.sleep(max(0.01, end - self.clock.time()))
        decision, self.est = choose(self.meter, self.clock.time(), est, transfer)
        self.pairs = decision["pairs"]
        if not self.pairs:
            return False
        schedule = decision["schedule"]
        self.steps = SPARSE_STEPS if schedule == "sparse" else FULL_STEPS
        self.note("disk_after_smoke", **pod.space(self.pairs))
        record(
            self.ledger / "design.json",
            dict(
                decision,
                order=design(self.pairs),
                order_seed=20261213,
                eval_steps=self.steps,
            ),
        )
        pod.job(
            "freeze",
            ["freeze", "--schedule", schedule, "--pairs", str(self.pairs)],
            150,
        )
        plan = pod.read("protocol.json")
        verify_plan(self.original, plan)
        check(
            scheduled_steps(plan) == self.steps
            and plan["pairs"] == self.pairs
            and pod.read("evidence/freeze.json")
            == dict(protocol_id=plan["protocol_id"])
            and all(
                digest(local / "smoke" / k / "terminal.json") == v
                for k, v in plan["smoke"].items()
            ),
            "new freeze and measured evidence differ",
        )
        record(self.ledger / "freeze.json", dict(protocol_id=plan["protocol_id"]))
        check_selection(self.ledger, plan)
        self.plan = plan
        self.note(
            "frozen",
            pairs=self.pairs,
            eval_steps=self.steps,
            **lineage(plan, self.device["name"]),
        )
        return True

    def formal(self):
        check(
            self.allowed("remeasure-base", self.est.base + self.est.export),
            "base over budget",
        )
        start = self.meter.cost(self.clock.time())
        elapsed = self.job("base", ["evaluate", "--stage", "base"], self.est.base)
        sent = self.clock.time()
        self.transfer_failed = True
        snap = self.pod.export(
            "baseline", guard(self.meter, sent, self.est.export, self.est.close)
        )
        self.pod.renew(300)
        proof = replay_base(
            self.ledger, snap, self.plan, self.device, self.clock.time() + 300
        )
        record(self.ledger / "base-comparison.json", dict(proof, snapshot=snap))
        self.est = self.est.update(base=elapsed, export=self.clock.time() - sent)
        self.after_base = self.meter.cost(self.clock.time())
        self.costs["by_attempt"][self.plan["protocol_id"]] = self.after_base - start
        self.note("base_replayed", snapshot=snap, **proof)
        self.dirty = self.transfer_failed = False
        check(proof["passed"] is True, "base mismatch: stop GPU, preserve volume")
        check(
            self.allowed("new-S1", self.est.initial() - self.est.base + BIND),
            "S1 over budget",
        )
        elapsed = self.job("train-S1", ["train", "--stage", "S1"], self.est.s1)
        rows = [
            json.loads(x)
            for x in self.pod.command(
                shell("head", "-n", "8", ROOT + "/runs/S1/metrics.jsonl")
            ).splitlines()
        ]
        check([x["step"] for x in rows] == list(range(1, 9)), "incomplete S1 times")
        self.est, mean, scale = adjusted(
            self.est,
            [x["step_elapsed_seconds"] for x in rows],
            elapsed,
            self.smoke_mean,
        )
        self.note(
            "first_eight", s_per_step=mean, scale=scale, reference=self.smoke_mean
        )
        self.est = self.est.update(merge=self.job("merge", ["merge"], self.est.merge))
        self.job("bind", ["bind"], BIND)
        binding = self.pod.read("evidence/e535-source.json")
        check(
            binding["s1_source_id"] != OLD_SOURCE
            and all(
                binding[k] == v
                for k, v in lineage(self.plan, self.device["name"]).items()
            ),
            "wrong S1 source",
        )
        self.note("independent_source", **binding)
        check(
            self.allowed(
                "bank-and-S1-panel",
                self.est.bank + self.est.full + self.est.kl + self.est.export,
            ),
            "bank over budget",
        )
        return super().formal()


def run(config, bundle, analysis, output, old, pin, retirement):
    check_limit()
    meter = validate(config, time.time())
    folder = old.parent
    proof = read(folder / "audit-699e81c5.json")
    check(
        digest(folder / "audit-699e81c5.json") == AUDIT
        and proof["correct"] == OLD_COUNTS
        and digest(folder / "retired-e533.json") == RETIRED
        and read(folder / "retired-e533.json") == retirement
        and retirement["old_pod_id"] != config["pod_id"]
        and retirement["replacement"] == 2
        and meter.prior_usd >= retirement["settled_spend_usd"]
        and config["bundle_sha256"] == digest(bundle)
        and pin.is_file()
        and (analysis / "pilot06_analysis/__main__.py").is_file(),
        "missing handover",
    )
    output.mkdir(exist_ok=False)
    check(
        shutil.disk_usage(output).free >= 150_000_000_000, "insufficient local storage"
    )
    sys.path.insert(0, str(analysis.resolve()))
    pod = TierPod(config, output, pin, meter.deadline(LIMIT) - 180)
    task = Alternate(pod, output, analysis.resolve(), meter)
    task.original = read(folder / "audit-699e81c5/protocol.json")
    return task.execute(bundle, config)
