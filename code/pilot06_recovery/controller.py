"""e532: one serial handover to a verified S1 on the original volume.

Only a clean S1 and its merge may be imported. Campaign.execute, snapshot,
measure, admission, timeouts and weighted final verification remain in force.
"""

import json
import shutil
import subprocess
import time

from pilot06_ops.bundle import digest, record
from pilot06_ops.budget import Estimate, FULL_STEPS, NO_START, can_start, design
from pilot06_ops.campaign import Campaign, validate
from pilot06_ops.receipts import check_selection, read
from pilot06_ops.transfer import send_bundle
from pilot06_ops.transport import HOME, ROOT, PY, VOLUME, Pod, shell
from pilot06_ops.verify import check, inventory, stream, training
from . import FAILED, PARTIAL, PINS, PROTOCOL, SOURCE, WEIGHTS


def recovery_inputs(old):
    events = [
        json.loads(line) for line in (old / "events.jsonl").read_bytes().splitlines()
    ]

    def one(kind):
        (value,) = [e for e in events if e["event"] == kind]
        return value

    check(
        events[-1]["event"] == "request_sent_verify_console"
        and events[-1]["action"] == "stop"
        and one("closing")["result"] == "interrupted"
        and one("closing")["completed"] == [],
        "not the interrupted campaign",
    )
    snap = one("partial_copy")["snapshot"]
    path = old / "snapshot-partial.tar.gz"
    check(
        path.stat().st_size == snap["bytes"]
        and digest(path) == snap["sha256"] == PARTIAL,
        "partial archive",
    )
    check(
        read(old / "freeze.json") == dict(protocol_id=PROTOCOL)
        and one("frozen")["pairs"] == 3
        and one("frozen")["eval_steps"] == list(FULL_STEPS),
        "wrong freeze",
    )
    exits = [e for e in events if e["event"] == "exited"]
    check(
        [e["label"] for e in exits] == ["base", "train-S1", "merge"],
        "unexpected previous work",
    )
    est = Estimate(**one("pre_freeze")["durations_s"]).update(
        base=exits[0]["wall_s"], s1=exits[1]["wall_s"], merge=exits[2]["wall_s"]
    )
    check(est.close >= 9000 and est.middle_count == 8, "missing close or full panels")
    return (
        est,
        events[-1]["projected_spend_to_date_usd"],
        one("admission")["projected_spend_to_date_usd"],
        exits[0]["projected_spend_to_date_usd"],
    )


def recovery_seconds(est):
    # Environment, pinned input checks, complete original S1 backup, isolate, new bank and S1 evaluation.
    return 900 + 180 + 1800 + 180 + est.bank + est.full + est.kl + est.export


def verify_backup(ledger, snap, deadline):
    path = ledger / snap["name"]
    check(
        snap["weights"] is True
        and digest(path) == snap["sha256"]
        and path.stat().st_size == snap["bytes"],
        "recovery backup hash failed",
    )
    dest = ledger / "verified-original"
    hashes = stream(path, dest, deadline)
    for name, value in {**PINS, "bank/terminal.json": FAILED}.items():
        check(hashes[name] == value, "interrupted source changed")
    check_selection(ledger, read(dest / "protocol.json"))
    for cell in ("S1", "I1-k1-s1", "I1-k4-s1"):
        training(dest, hashes, "smoke/" + cell, 8)
    for name in ("smoke/eval", "eval/base/000", "merged"):
        inventory(dest, hashes, name)
    training(dest, hashes, "runs/S1", 96)
    failed = read(dest / "bank/terminal.json")
    check(
        failed["status"] == "unresolved"
        and failed["returncode"] == 1
        and failed["s1_source_id"] == SOURCE,
        "wrong failure",
    )
    for prefix, k in (("bank", "files"), ("evidence/bank", "evidence")):
        check(
            {
                name[len(prefix) + 1 :]: h
                for name, h in hashes.items()
                if name.startswith(prefix + "/") and name != "bank/terminal.json"
            }
            == failed[k],
            "failure archive incomplete",
        )
    check(
        hashes["merged/model.safetensors"] == WEIGHTS
        and read(dest / "merged/merge.json")["s1_source_id"] == SOURCE
        and not (dest / "eval/S1").exists()
        and {x.name for x in (dest / "runs").iterdir()} == {"S1"},
        "unverified source or unexpected training",
    )
    return dict(
        snap, files_verified=len(hashes), s1_source_id=SOURCE, release_verified=False
    )


class RecoveryPod(Pod):
    def __init__(self, config, out, pin, stop_before):
        super().__init__(config, out)
        pins = [
            "-o",
            "UserKnownHostsFile=" + pin.resolve().as_posix(),
            "-o",
            "HostKeyAlgorithms=ssh-ed25519",
        ]
        self.ssh[1:1] = pins
        self.scp[2:2] = pins
        self.prior_interruptions = 1
        self.stop_before = stop_before

    def command(self, command, timeout=45):
        if "runpodctl" in command or "RUNPOD_POD_ID" in command:
            getid = (
                "bash -ic "
                + shell('printf "%s\\n" "$RUNPOD_POD_ID" >&3')
                + " 3>&1 >/dev/null 2>/dev/null"
            )
            command = (
                "export PATH=/opt/pilot06-control/bin:$PATH RUNPOD_NO_UPDATE_CHECK=1; "
                'export RUNPOD_POD_ID="$('
                + getid
                + ')" ; test "$RUNPOD_POD_ID" = '
                + self.pod
                + " || exit 71; "
                + command
            )
        return super().command(command, timeout)

    def arm(self, bundle, latest):
        latest = self.stop_before
        # A separate process stops this Pod even when the SSH client disappears.
        # The original volume is pinned by its freeze and exact terminal receipts.
        ident = 'test "$RUNPOD_POD_ID" = ' + shell(self.pod)
        check = (
            f"{ident} && command -v timeout && command -v runpodctl && "
            f"runpodctl pod stop --help >/dev/null && "
            f"runpodctl pod delete --help >/dev/null && "
            f"runpodctl pod get {self.pod} >/dev/null && "
            f"umask 077 && test -d /workspace && test ! -L {VOLUME} && test ! -L {ROOT} && "
            f"test -f {ROOT}/.pilot06.lock && test ! -e {ROOT}/eval/S1 && test ! -e {VOLUME}/e532-failed && "
            f"test ! -e {HOME} && cd {ROOT} && "
            f"printf '%s\\n' {shell(*(f'{v}  {k}' for k, v in {**PINS, 'bank/terminal.json': FAILED}.items()))} "
            f"| sha256sum -c - && mkdir {HOME}"
        )
        self.command(check)
        self.armed = True
        actual = (
            self.command("nvidia-smi --query-gpu=name --format=csv,noheader")
            .decode()
            .splitlines()
        )
        expected = {
            "A40": "NVIDIA A40",
            "RTX A5000": "NVIDIA RTX A5000",
            "RTX 3090": "NVIDIA GeForce RTX 3090",
        }
        if actual != [expected[self.gpu]]:
            raise RuntimeError("unexpected Pod GPU")
        if abs(int(self.command("date +%s")) - time.time()) > 20:
            raise RuntimeError("Pod and client clocks disagree")
        self.last = latest
        self.renew(180)
        watch = (
            f'cd {HOME} || exit 1; while [ "$(date +%s)" -lt "$(cat until)" ]; do sleep 5; done; '
            f"if test -d {ROOT} && test -x app/{PY}; then "
            f"cd app && timeout -k 5s 90s {PY} -m pilot06 --root {ROOT} archive --output {VOLUME}/emergency.tar.gz; fi; "
            f"{ident} && exec runpodctl pod stop {self.pod}"
        )
        self.command(
            "nohup bash -c "
            + shell(watch)
            + f" >{HOME}/watch.log 2>&1 </dev/null & echo $! > {HOME}/watch.pid"
        )
        self.command(f'kill -0 "$(cat {HOME}/watch.pid)"')
        test = self.local / "write-test"
        checkfile = self.local / "return-test"
        test.write_bytes(b"pilot-0.6B")
        subprocess.run(
            [*self.scp, test.name, f"{self.target}:{HOME}/write-test"],
            cwd=self.local,
            check=True,
            timeout=30,
        )
        subprocess.run(
            [*self.scp, f"{self.target}:{HOME}/write-test", checkfile.name],
            cwd=self.local,
            check=True,
            timeout=30,
        )
        if checkfile.read_bytes() != test.read_bytes():
            raise RuntimeError("SCP round trip failed")
        if (
            int(self.command(f"df -B1 --output=avail {HOME} | tail -1"))
            < 35_000_000_000
        ):
            raise RuntimeError(
                "insufficient container space for installation and transfers"
            )
        # Keep the model download cache on the disposable container disk.
        self.command(
            f"umask 077 && mkdir {HOME}/hub && test -d {ROOT}/data && test -d {ROOT}/base"
        )
        send_bundle(self, bundle, HOME)
        self.command(
            f"cd {HOME} && umask 077 && "
            f"echo '{digest(bundle)}  private.tar.gz' | sha256sum -c - && "
            "tar -xzf private.tar.gz && sha256sum -c SHA256SUMS",
            90,
        )

    def job(self, label, args, seconds):
        if args[0] in ("bank", "evaluate", "attest", "isolate"):
            check(args[0] != "evaluate" or args[2] in ("S1", "I1"), "never repeat base")
            elapsed = self.run(
                label, [PY, "-m", "pilot06_recovery", "--root", ROOT, *args], seconds
            )
            check(
                not self.command(
                    "nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits"
                ).strip(),
                "GPU process still present",
            )
            return elapsed
        check(
            args[0] in ("probe", "archive") or (args[:3] == ["train", "--stage", "I1"]),
            "recovery cannot change S1 or the frozen design",
        )
        return super().job(label, args, seconds)


class AfterMerge(Campaign):
    def smoke(self):
        # Replaces only the entry to formal work. There is no new calibration or design choice.
        self.pairs = 3
        self.steps = FULL_STEPS
        self.est, prior, admitted, self.after_base = recovery_inputs(self.old)
        check(self.meter.prior_usd >= prior, "past costs missing")
        self.costs["by_attempt"][PROTOCOL] = self.after_base - admitted
        for name in ("design.json", "freeze.json"):
            shutil.copyfile(self.old / name, self.ledger / name)
        check(
            self.allowed("rebuild-and-check-S1", recovery_seconds(self.est)),
            "cannot afford recovery",
        )
        self.note("recovery_space", **self.pod.space(self.pairs))
        self.pod.run("install", ["bash", "pilot06/install.sh"], 900)
        self.job("attest", ["attest"], 180)
        check_selection(self.ledger, self.pod.read("protocol.json"))
        deadline = self.clock.time() + 1800
        self.transfer_failed = True
        snap = self.pod.export("original", 1500, weights=True)
        self.pod.renew(360)
        proof = verify_backup(self.ledger, snap, deadline)
        record(self.ledger / "original-receipt.json", proof)
        self.transfer_failed = False
        self.note("original_verified", **proof)
        self.job("isolate", ["isolate"], 180)
        return True

    def formal(self):
        # Includes storage, the failed bank and the new deployment exactly once.
        begin = self.after_base
        bank = self.job("bank", ["bank"], self.est.bank)
        self.est = self.est.update(bank=bank)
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


def run(config, bundle, analysis, output, old, pin):
    meter = validate(config, time.time())
    est, prior, _, _ = recovery_inputs(old)
    check(
        config["gpu"] == "RTX A5000"
        and meter.prior_usd >= prior
        and can_start(meter, time.time(), recovery_seconds(est), est.close)
        and digest(bundle) == config["bundle_sha256"]
        and pin.is_file()
        and (analysis / "pilot06_analysis/__main__.py").is_file(),
        "unauthorized recovery inputs",
    )
    output.mkdir(exist_ok=False)
    check(shutil.disk_usage(output).free >= 100_000_000_000, "backup space required")
    pod = RecoveryPod(config, output, pin, meter.deadline(NO_START) - 180)
    campaign = AfterMerge(pod, output, analysis.resolve(), meter)
    campaign.old = old
    return campaign.execute(bundle, config)
