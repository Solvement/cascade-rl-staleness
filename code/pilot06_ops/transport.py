"""Synchronous SSH to one dedicated, already started Pod. No provisioning or account credentials."""

import ipaddress
import json
import shutil
from pathlib import Path
import re
import shlex
import subprocess
import time

from .bundle import digest
from .transfer import send_bundle

HOME = "/opt/pilot-0.6B"
VOLUME = "/workspace/pilot-0.6B"
ROOT = VOLUME + "/results"
PY = ".venv-pilot06/bin/python"


def shell(*args):
    return shlex.join([str(x) for x in args])


class Pod:
    def __init__(self, cfg, local):
        self.pod = cfg["pod_id"]
        self.gpu = cfg["gpu"]
        self.disposable = cfg.get("dedicated_disposable_pod") == self.pod
        ip = ipaddress.IPv4Address(cfg["ip"])
        if not ip.is_global or not re.fullmatch(r"[a-z0-9]{6,40}", self.pod):
            raise ValueError("need the public endpoint and dedicated RunPod ID")
        port = int(cfg["port"])
        if not 1 <= port <= 65535:
            raise ValueError("invalid port")
        self.target = f"root@{ip}"
        self.local = local
        common = [
            "-o",
            "BatchMode=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "ForwardAgent=no",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-i",
            str(Path.home() / ".ssh/project3-pilot06-runpod"),
        ]
        self.ssh = ["ssh", *common, "-p", str(port), self.target]
        self.scp = ["scp", "-q", *common, "-P", str(port)]
        self.armed = False
        self.last = 0

    def command(self, command, timeout=45):
        # Never echo the remote environment, private trace text or CLI account response.
        r = subprocess.run(
            [*self.ssh, command], stdout=subprocess.PIPE, timeout=timeout
        )
        if r.returncode:
            raise RuntimeError(f"remote command failed ({r.returncode})")
        return r.stdout

    def arm(self, bundle, latest):
        # A separate process stops this Pod even when the SSH client disappears.
        # Before any files move, require a dedicated, empty project location.
        ident = 'test "$RUNPOD_POD_ID" = ' + shell(self.pod)
        check = (
            f"{ident} && command -v timeout && command -v runpodctl && "
            f"runpodctl pod stop --help >/dev/null && "
            f"runpodctl pod delete --help >/dev/null && "
            f"runpodctl pod get {self.pod} >/dev/null && "
            f"umask 077 && test -d /workspace && mkdir {HOME} && mkdir {VOLUME}"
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
            [*self.scp, test.name, f"{self.target}:{VOLUME}/write-test"],
            cwd=self.local,
            check=True,
            timeout=30,
        )
        subprocess.run(
            [*self.scp, f"{self.target}:{VOLUME}/write-test", checkfile.name],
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
            f"umask 077 && mkdir {ROOT} {HOME}/hub && ln -s {HOME}/hub {ROOT}/.cache"
        )
        send_bundle(self, bundle, HOME)
        self.command(
            f"cd {HOME} && umask 077 && "
            f"echo '{digest(bundle)}  private.tar.gz' | sha256sum -c - && "
            "tar -xzf private.tar.gz && sha256sum -c SHA256SUMS",
            90,
        )

    def renew(self, seconds):
        # No work is authorized beyond this absolute time, even with a live client.
        end = int(min(self.last, time.time() + seconds + 180))
        if not self.armed or end <= time.time():
            raise RuntimeError("expired Pod lease")
        self.command(
            f"cd {HOME} && printf '%s\\n' {end} > new-until && mv new-until until"
        )

    def set_deadline(self, deadline):
        self.last = deadline
        self.renew(30)

    def run(self, label, args, seconds):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", label) or seconds <= 0:
            raise ValueError("unsafe label or timeout")
        seconds = int(seconds)
        self.renew(seconds)
        # Exclusive log creation protects against reconnects and ambiguous SSH status.
        task = (
            f"cd {HOME}/app && umask 077 && set -C && "
            "unset PYTHONPATH PYTHONHOME VIRTUAL_ENV && export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 && "
            f'kill -0 "$(cat ../watch.pid)" && '
            f"timeout -k 30s {seconds}s {shell(*args)} > ../{label}.log 2>&1; "
            f'rc=$?; echo "$rc" > {HOME}/{label}.pending && mv {HOME}/{label}.pending {HOME}/{label}.done'
        )
        start = time.monotonic()
        # Exactly one detached launch. A missing reply can only cause observation.
        cmd = f"mkdir {HOME}/{label}.lock || exit 1; nohup bash -c {shell(task)} </dev/null >/dev/null 2>&1 &"
        try:
            self.command(cmd)
        except (subprocess.TimeoutExpired, RuntimeError):
            if (
                self.command(f"test -d {HOME}/{label}.lock && echo registered").strip()
                != b"registered"
            ):
                raise
        until = start + seconds + 75
        missing_since = None
        while time.monotonic() < until:
            time.sleep(min(10, max(1, seconds // 100)))
            try:
                state = self.command(
                    f"if test -f {HOME}/{label}.done; then cat {HOME}/{label}.done; else echo pending; fi"
                ).strip()
            except (RuntimeError, subprocess.TimeoutExpired):
                missing_since = missing_since or time.monotonic()
                if time.monotonic() - missing_since > 600:
                    raise
                continue
            missing_since = None
            if state == b"0":
                return time.monotonic() - start
            if state != b"pending":
                raise RuntimeError("nonzero exit from " + label)
        raise TimeoutError("no clean exit receipt for " + label)

    def job(self, label, args, seconds):
        elapsed = self.run(label, [PY, "-m", "pilot06", "--root", ROOT, *args], seconds)
        if args[0] != "archive":
            # Before the next operation, require the sole device to have no compute clients.
            active = self.command(
                "nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits"
            )
            if active.strip():
                raise RuntimeError("GPU compute process still present after " + label)
        return elapsed

    def space(self, pairs):
        # Three 8-step probes each include exactly one checkpoint.
        largest = max(
            int(self.command(f"du -sb {ROOT}/smoke/{name}/checkpoint-8 | cut -f1"))
            for name in ("S1", "I1-k1-s1", "I1-k4-s1")
        )
        used = int(self.command(f"du -sb {ROOT} | cut -f1"))
        free = int(self.command(f"df -B1 --output=avail {VOLUME} | tail -1"))
        growth = (12 + 36 * pairs) * largest + 2_000_000_000
        if (
            free < 2 * growth + used + 10**10
            or shutil.disk_usage(self.local).free < growth + used + 10**10
        ):
            raise RuntimeError(
                "insufficient space for projected checkpoints and final export"
            )
        return dict(
            max_checkpoint_bytes=largest, current_bytes=used, available_bytes=free
        )

    def read(self, rel):
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError("unexpected result path")
        return json.loads(self.command(shell("cat", ROOT + "/" + rel)))

    def export(self, label, seconds, weights=False):
        deadline = time.monotonic() + seconds

        def left():
            remaining = int(deadline - time.monotonic())
            if remaining <= 0:
                raise TimeoutError("export window expired")
            return remaining

        self.renew(left())
        partition = VOLUME if label == "final" else HOME
        free = int(self.command(f"df -B1 --output=avail {partition} | tail -1"))
        if weights:
            volume = int(self.command(f"du -sb {ROOT} | cut -f1", 120))
            if min(free, shutil.disk_usage(self.local).free) < volume + 10**10:
                raise RuntimeError("insufficient space for complete private export")
        elif min(free, shutil.disk_usage(self.local).free) < 5_000_000_000:
            raise RuntimeError("insufficient space for evidence export")
        name = f"snapshot-{label}.tar.gz"
        remote = f"{partition}/{name}"
        self.job(
            f"export-{label}",
            ["archive", "--output", remote] + (["--weights"] if weights else []),
            left(),
        )
        self.renew(left())
        receipt = json.loads(
            self.command(shell("tail", "-n", "1", f"{HOME}/export-{label}.log"))
        )
        expected = receipt["sha256"]
        if (
            receipt["weights"] is not weights
            or not re.fullmatch(r"[a-f0-9]{64}", expected)
            or type(receipt["bytes"]) is not int
            or receipt["bytes"] <= 0
        ):
            raise ValueError("incorrect archive receipt")
        dest = self.local / name
        part = dest.with_suffix(".part")
        if part.exists() or dest.exists():
            raise FileExistsError(dest)
        subprocess.run(
            [*self.scp, f"{self.target}:{remote}", part.name],
            cwd=self.local,
            check=True,
            timeout=left(),
        )
        if part.stat().st_size != receipt["bytes"] or digest(part) != expected:
            raise ValueError("archive transfer hash mismatch")
        part.rename(dest)
        return dict(
            name=name, sha256=expected, bytes=dest.stat().st_size, weights=weights
        )

    def close(self, full_receipt=None):
        if self.armed:
            # A disconnected SSH channel is not proof of billing termination.
            action = "stop"
            if (
                self.disposable
                and full_receipt
                and full_receipt.get("weights") is True
                and full_receipt.get("release_verified") is True
                and full_receipt["name"]
                in ("snapshot-final.tar.gz", "snapshot-timing.tar.gz")
                and (self.local / full_receipt["name"]).stat().st_size
                == full_receipt["bytes"]
                and full_receipt["bytes"] > 0
            ):
                action = "delete"
            self.command(
                'test "$RUNPOD_POD_ID" = '
                + shell(self.pod)
                + f" && runpodctl pod {action} {self.pod} </dev/null"
            )
            return action
