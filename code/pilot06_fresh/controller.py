"""e533e: last replacement only, after the original Pod has been retired.

No account or allocation code. Use the serial operator's pinned SSH key, paid
start time, preflight and 19.50 host imports. Never restart a stopped campaign.
"""

import json
import shutil
import sys
import time

from pilot06_ops import budget, campaign
from pilot06_ops.budget import FULL_STEPS, can_start, guard
from pilot06_ops.bundle import record, digest
from pilot06_ops.receipts import read, check_selection
from pilot06_ops.transport import ROOT, PY, Pod, shell
from pilot06_ops.verify import inventory, stream
from pilot06_recovery import controller as recovery
from . import LIMIT, OLD_COUNTS, OLD_PLAN, OLD_SOURCE, AUDIT, TIMING
from .criteria import check, compare, adjust, verify_refreeze
from .history import send_history
from .stage import lineage

# A fixed allowance for installation, transfer and import, not a new timing hour.
SETUP = 900 + 600 + 1200 + 240


class FreshPod(recovery.RecoveryPod):
    def arm(self, bundle, latest):
        # Require an empty volume, not the old S1 and failed bank.
        Pod.arm(self, bundle, self.stop_before)

    def job(self, label, args, seconds):
        if args[0] in ("import-timing", "bind"):
            argv = [PY, "-m", "pilot06_fresh.stage", *args]
        elif args[0] == "bank" or args[0] == "evaluate" and args[2] != "base":
            argv = [PY, "-m", "pilot06_bound", "--root", ROOT, *args]
        else:
            check(
                args[0]
                in (
                    "prepare",
                    "check",
                    "evaluate",
                    "train",
                    "merge",
                    "probe",
                    "archive",
                ),
                "no new timing or design selection",
            )
            return Pod.job(self, label, args, seconds)
        elapsed = self.run(label, argv, seconds)
        check(
            not self.command(
                "nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits"
            ).strip(),
            "GPU client still present",
        )
        return elapsed


def replay_base(dest, expected):
    from pilot06_analysis.common import identity
    from pilot06_analysis.report import Archive
    from pilot06_analysis.panels import FULL

    audit = Archive(dest, False, {})
    p = audit.plan
    verify_refreeze(expected, p)
    check(read(dest / "evidence/e533.json") == lineage(p), "invalid timing reuse")
    check(
        not any(
            (dest / name).exists()
            for name in ("runs", "bank", "merged", "probe", "evidence/runs")
        )
        and {f.name for f in (dest / "eval").iterdir()} == {"base"}
        and {f.name for f in (dest / "evidence/eval").iterdir()} == {"base"},
        "unexpected formal work before base approval",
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


def verify_base(ledger, snap, expected, deadline):
    path = ledger / snap["name"]
    check(
        path.name == "snapshot-baseline.tar.gz"
        and snap["weights"] is False
        and digest(path) == snap["sha256"]
        and path.stat().st_size == snap["bytes"],
        "incomplete baseline export",
    )
    dest = ledger / "verified-baseline"
    hashes = stream(path, dest, deadline)
    inventory(dest, hashes, "eval/base/000")
    check_selection(ledger, read(dest / "protocol.json"))
    return replay_base(dest, expected)


class Replacement(recovery.AfterMerge):
    def smoke(self):
        # No new calibration. Transfer the already verified TIMING archive, never
        # an old formal checkpoint. Require native freeze() to recheck each hash.
        self.pairs = 3
        self.steps = FULL_STEPS
        self.note(
            "timing_import_only", archive_sha256=TIMING, original_protocol_id=OLD_PLAN
        )
        self.pod.run("install", ["bash", "pilot06/install.sh"], 900)
        self.job(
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
            300,
        )
        self.dirty = True
        self.job("check", ["check"], 100)
        send_history(self.pod, self.old / "snapshot-timing.tar.gz", 1200)
        self.job("import-timing", ["import-timing"], 160)
        plan = self.pod.read("protocol.json")
        verify_refreeze(self.original, plan)
        check(
            self.pod.read("evidence/e533.json") == lineage(plan),
            "invalid replacement receipt",
        )
        shutil.copyfile(self.old / "design.json", self.ledger / "design.json")
        record(self.ledger / "freeze.json", dict(protocol_id=plan["protocol_id"]))
        check_selection(self.ledger, plan)
        self.plan = plan
        self.note("fixed_design", **lineage(plan), **self.pod.space(self.pairs))
        return True

    def remeasure(self):
        check(
            self.allowed("remeasure-base", self.est.base + self.est.export),
            "budget before base",
        )
        start = self.meter.cost(self.clock.time())
        elapsed = self.job("base", ["evaluate", "--stage", "base"], self.est.base)
        export_start = self.clock.time()
        self.transfer_failed = True
        snap = self.pod.export(
            "baseline", guard(self.meter, export_start, self.est.export, self.est.close)
        )
        self.pod.renew(300)
        proof = verify_base(self.ledger, snap, self.original, self.clock.time() + 300)
        check(
            proof["protocol_id"] == self.plan["protocol_id"],
            "baseline from different campaign",
        )
        record(self.ledger / "base-comparison.json", dict(proof, snapshot=snap))
        self.est = self.est.update(
            base=elapsed, export=self.clock.time() - export_start
        )
        self.after_base = self.meter.cost(self.clock.time())
        self.costs["by_attempt"][self.plan["protocol_id"]] = self.after_base - start
        self.note("base_replayed", snapshot=snap, **proof)
        self.dirty = self.transfer_failed = False
        # Raising here invokes the original stop-only close path, never delete.
        check(
            proof["passed"] is True,
            "base mismatch: stop GPU and preserve volume for adjudication",
        )

    def formal(self):
        self.remeasure()
        check(
            self.allowed("new-S1", self.est.initial() - self.est.base + 90),
            "budget before new S1",
        )
        elapsed = self.job("train-S1", ["train", "--stage", "S1"], self.est.s1)
        rows = [
            json.loads(x)
            for x in self.pod.command(
                shell("head", "-n", "8", ROOT + "/runs/S1/metrics.jsonl")
            ).splitlines()
        ]
        check(
            [row["step"] for row in rows] == list(range(1, 9)),
            "invalid first eight S1 steps",
        )
        self.est, mean, scale = adjust(
            self.est, [x["step_elapsed_seconds"] for x in rows], elapsed
        )
        self.note(
            "first_eight",
            s_per_step=mean,
            scale=scale,
            i1_k4=self.est.i1_k4,
            i1_k1=self.est.i1_k1,
        )
        merge = self.job("merge", ["merge"], self.est.merge)
        self.est = self.est.update(merge=merge)
        self.job("bind", ["bind"], 90)
        binding = self.pod.read("evidence/e533-source.json")
        check(
            binding["s1_source_id"] != OLD_SOURCE
            and binding["protocol_id"] == self.plan["protocol_id"],
            "invalid merged S1",
        )
        self.note("independent_source", **binding)
        check(
            self.allowed(
                "bank-and-S1-panel",
                self.est.bank + self.est.full + self.est.kl + self.est.export,
            ),
            "budget before bank",
        )
        # The original recovery sequence does not train S1. It builds and checks
        # the bank, verifies the S1 gain locally and prices each remaining arm.
        return super().formal()


def check_limit():
    check(
        budget.NO_START == campaign.NO_START == recovery.NO_START == LIMIT
        and recovery.AfterMerge.execute.__globals__["NO_START"] == LIMIT
        and guard.__globals__["NO_START"] == can_start.__globals__["NO_START"] == LIMIT
        and budget.HARD == 20,
        "wrong host limit",
    )


def run(config, bundle, analysis, output, old, pin, retirement):
    check_limit()
    meter = campaign.validate(config, time.time())
    est, prior, _, _ = recovery.recovery_inputs(old)
    proof = read(old.parent / "audit-699e81c5.json")
    check(
        digest(old.parent / "audit-699e81c5.json") == AUDIT
        and proof["correct"] == OLD_COUNTS
        and digest(old / "events.jsonl") == proof["events_sha256"]
        and digest(old / "snapshot-timing.tar.gz") == TIMING,
        "missing prior evidence",
    )
    old_id = read(old.parent / "pod-02.json")["pod_id"]
    check(
        retirement["old_pod_id"] == old_id != config["pod_id"]
        and retirement["resources_zero"] is True
        and retirement["no_s1_i1_evaluation"] is True
        and retirement["waiting_expired"] is True
        and retirement["reviewed_bundle_sha256"]
        == config["bundle_sha256"]
        == digest(bundle)
        and retirement["secure_cloud"] is True
        and retirement["replacement"] == 2
        and meter.prior_usd >= max(prior, retirement["settled_spend_usd"])
        and config["gpu"] == "RTX A5000"
        and pin.is_file()
        and (analysis / "pilot06_analysis/__main__.py").is_file(),
        "unapproved replacement",
    )
    check(
        can_start(meter, time.time(), SETUP + est.base + est.export, est.close),
        "insufficient setup budget",
    )
    output.mkdir(exist_ok=False)
    check(
        shutil.disk_usage(output).free >= 100_000_000_000, "insufficient backup space"
    )
    sys.path.insert(0, str(analysis.resolve()))
    pod = FreshPod(config, output, pin, meter.deadline(LIMIT) - 180)
    task = Replacement(pod, output, analysis.resolve(), meter)
    task.old = old
    task.original = read(old.parent / "audit-699e81c5/protocol.json")
    task.est = est
    return task.execute(bundle, config)
