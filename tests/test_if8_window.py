"""Offline only. No scheduler command, network, GPU, or training process."""
import csv
import io
import json
import os
import runpy
import signal
import subprocess
import sys
import tarfile
import threading
from time import perf_counter_ns
import sysconfig
from dataclasses import replace
from types import ModuleType
from unittest.mock import Mock, patch

import pytest

from hpc.if8_window import guard, package, payload, policy, watch
from hpc.if8_window.guard import Attempt, Clock, Guard, Store
from hpc.if8_window.policy import (ACCOUNT, CPU, GPU, Evidence, Job, Refused, Window,
                                   epoch, preconditions, stamp)
from hpc.if8_window.watch import Watch
from hpc.if8_window.telemetry import Reading

T = epoch("2026-12-12T23:58:00Z")
ROOT = package.ROOT
PIN = ROOT / "docs/g0/if8-native-fix-manifest.json"


def cold(node, age):
    return ("b-19-" + node, T - age - 90, T - age - 5, T - age, "RUNNING", GPU, "gpu:a100:1")


CPU_JOB = Job("100", "alice", ACCOUNT, CPU, "IF8w-guard", T-25, 0, "RUNNING", T, T+1920, 1920)
E = Evidence(T, ACCOUNT, "alice", 18000, 865, 23, ("100",), (cold("10", 550), cold("20", 250)),
             frozenset(), True, 920, (7523, 6376), prohibition=False, independent_guard=True,
             share_checked=True, timing_basis="first-run scenario",
             disclosed=frozenset({"early CPU loss", "incomplete checkpoint", "1800s exposure",
                                  "unknown reclamation", "unmeasured IF8"}))


class Rig:
    simulated = True

    def __init__(self, root, sha="a"*64):
        self.t = T+4
        self.cpu = CPU_JOB
        self.w = Window(self.cpu, T-30, sha)
        self.store = Store(root)
        self.g = Guard(self.w, self.store, self, self.now)
        self.j = Job("101", "alice", ACCOUNT, GPU, self.w.tag, T+5, 0, "PENDING", 0, 0,
                     1080, T+185, T+1590, gpus=1)
        self.history, self.cancelled, self.errors = [], [], 0

    def now(self):
        return self.t

    def lookup(self, jid):
        assert jid == "101"
        return self.j

    def prior_records(self):
        return policy.records(ROOT)

    def snapshot(self, identity):
        if self.errors:
            self.errors -= 1
            raise ConnectionError
        claim = self.store.record("batch") if (self.store.root / "batch").exists() else None
        return self.cpu, self.j, self.history, claim

    def cancel_if_same(self, identity):
        assert self.j.identity() == identity
        self.cancelled.append(self.j.phase)

    def bind(self, delay=5):
        self.g.prepare(self.cpu, E)
        self.t = T + 5 + delay
        self.g.bind(self.j, T+5)
        self.g.tick()

    def advance(self, dt):
        self.t += dt
        self.g.tick()

    def until(self, offset):
        while self.t < T + offset:
            self.advance(min(6, T+offset-self.t))

    def running(self, start=190):
        self.until(start)
        self.j = replace(self.j, start=self.t, end=self.t+1080, phase="RUNNING")
        self.g.tick()
        return Watch(self.w, self.j, self.store, self.now)

    def done(self, out):
        self.j = replace(self.j, phase="COMPLETED", end=self.t)
        self.advance(1)
        self.cpu = replace(self.cpu, phase="COMPLETED", end=self.t+1)
        return self.verify(out)

    def verify(self, out):
        last = Attempt(self.j.restart, "999", int(self.j.end-self.j.start), True)
        return watch.reconcile(self.store, self.w, self.cpu, self.j, self.history+[last], out)


class Child:
    def __init__(self, result=None):
        self.index = -1
        self.result = result
        self.stopped = self.started = False

    def start(self):
        self.started = True

    def progress(self):
        self.index += 1
        return watch.STAGES[self.index], self.result

    def poll(self):
        return 0 if self.index == 5 else None

    def stop(self):
        self.stopped = True


def test_frozen_accounting():
    assert policy.baseline(ROOT) == (7523, 6376)
    assert policy.LEFT - policy.RESERVE == 8677
    rows = (ROOT / "docs/g0/window-gpu.psv").read_text().splitlines()
    cpu = {"74986": "COMPLETED", "75819": "CANCELLED"}
    csv_rows = list(csv.DictReader((ROOT / "docs/plan/e0-attempts.csv").read_text().splitlines()))
    assert policy.ledger(reversed(rows), cpu, csv_rows) == (7523, 6376)
    for entries, pair, attempts in ((rows[1:], cpu, csv_rows), (rows+rows[:1], cpu, csv_rows),
                                    (rows, {}, csv_rows), (rows, cpu, csv_rows[:52])):
        with pytest.raises(Refused):
            policy.ledger(entries, pair, attempts)


@pytest.mark.parametrize("changes", [
    dict(association="other"), dict(user="someone"), dict(measured=T-31), dict(limit=0),
    dict(raw=17980), dict(raw=17100), dict(outstanding=-1), dict(outstanding=17120),
    dict(queue=("100", "101")), dict(course_reviewed=False), dict(projected_seconds=1068),
    dict(projected_seconds=float("nan")), dict(prior=(6459, 0)), dict(excluded={"b-19-10"}),
    dict(prohibition=True), dict(prohibition=None), dict(independent_guard=False),
    dict(share_checked=False), dict(timing_basis="unknown"), dict(cpu_reclaim_seconds=1000),
    dict(disclosed=frozenset()), dict(projected_seconds=934), dict(projected_seconds=1164),
    dict(nodes=(cold("10", 301), cold("20", 301))), dict(nodes=(cold("10", 30), cold("10", 60))),
    dict(nodes=(cold("10", 601), cold("20", 5))),
    dict(nodes=(cold("10", 30), cold("20", 60)[:4] + ("CONFIGURING", GPU, "gpu:a100:1")))])
def test_preflight_denies(changes):
    assert preconditions(E, "alice", "100", T) == 17112*60 - 1800
    with pytest.raises(Refused):
        preconditions(replace(E, **changes), "alice", "100", T)


def test_clock():
    assert epoch("2026-12-12T18:58:00-05:00") == T
    assert stamp(T+1590) == "2026-12-13T00:24:30+00:00"
    with pytest.raises(Refused):
        epoch("2026-12-12T18:58:00")
    reading = [T, 1]
    clock = Clock(lambda: reading[0], lambda: reading[1])
    reading[:] = T+1, 4
    assert clock() == T+3
    reading[0] -= 1
    with pytest.raises(Refused):
        clock()
    reading[0] = T+10
    with pytest.raises(Refused):
        clock()


def test_cpu_anchor(tmp_path):
    r = Rig(tmp_path)
    for bad in (replace(r.cpu, restart=1), replace(r.cpu, start=T+1), replace(r.cpu, end=T+1889),
                replace(r.cpu, limit=1921), replace(r.cpu, gpus=1)):
        with pytest.raises(Refused):
            r.w.ready(bad, T+5, initial=True)
    for limit in (1889, 1921):
        bad = replace(r.cpu, limit=limit, end=T+limit)
        with pytest.raises(Refused):
            replace(r.w, cpu=bad).ready(bad, T+5, initial=True)
    edge = replace(r.cpu, end=T+1890)
    replace(r.w, cpu=edge).ready(edge, T+5, initial=True)
    with pytest.raises(Refused):
        replace(r.w, created=T-300).ready(r.cpu, T+1, initial=True)
    with pytest.raises(Refused):
        r.w.ready(r.cpu, T+61, initial=True)


@pytest.mark.parametrize("delay", [5, 37, 60, 61])
def test_binding_slack(tmp_path, delay):
    r = Rig(tmp_path)
    if delay > 60:
        with pytest.raises(Refused):
            r.bind(delay)
        assert r.cancelled == ["PENDING"]
        return
    r.bind(delay)
    assert r.store.read("lease")["deadline"] == T+1590
    with pytest.raises(FileExistsError):
        Rig(tmp_path).bind()
    with pytest.raises(Refused):
        r.g.bind(r.j, T+5)
    r.g.abort()
    assert r.cancelled == ["PENDING"]
    assert not (r.store.root / "lease").exists()
    with pytest.raises(FileExistsError):
        Rig(tmp_path).bind()


def test_heartbeat_replacement_and_revoke_during_open_read(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    host = r.running()
    host.claim(r.advance)
    lease = r.store.root / "lease"
    seq = r.g.seq
    with guard._lease_reader(lease) as old:
        r.advance(.25)
        assert not os.path.samestat(lease.lstat(), os.fstat(old.fileno()))
        assert json.load(old)["payload"]["seq"] == seq
        host.inspect()
        assert host.seq == seq + 1 and not (r.store.root / "lease.part").exists()
    with guard._lease_reader(lease) as current:
        r.g.abort()
        assert json.load(current)["payload"]["seq"] == seq + 1
        assert (r.store.root / "revoked").exists() and not lease.exists()
        with pytest.raises(Refused, match="Revoked"):
            host.inspect()


def test_store_does_not_accept_replaced_lease(tmp_path,monkeypatch):
    r = Rig(tmp_path)
    r.bind()
    host = r.running()
    host.claim(r.advance)
    reader, calls = guard._lease_reader, []
    def overlap(path):
        opened = reader(path)
        calls.append(path)
        if len(calls) == 1:
            r.advance(.25)
        return opened
    monkeypatch.setattr(guard, "_lease_reader", overlap)
    host.inspect()
    assert len(calls) == 2 and host.seq == r.g.seq

@pytest.mark.parametrize("updates", [dict(name="old"), dict(jid="98"), dict(user="other"),
                                     dict(account="other"), dict(partition="other"),
                                     dict(original=T-100)])
def test_never_cancel_other_job(tmp_path, updates):
    r = Rig(tmp_path)
    r.bind()
    r.j = replace(r.j, **updates)
    with pytest.raises(Refused):
        r.g.tick()
    assert r.cancelled == [] and r.g.closed


def test_terminal_failure(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.running().claim()
    r.j = replace(r.j, phase="OUT_OF_MEMORY")
    with pytest.raises(Refused, match="OUT_OF_MEMORY"):
        r.g.tick()
    assert r.g.closed and not r.cancelled


@pytest.mark.parametrize("phase", ["PENDING", "CONFIGURING", "RUNNING"])
def test_signal_during_supervision(tmp_path, phase):
    r = Rig(tmp_path)
    r.bind()
    if phase == "RUNNING":
        r.running().claim()
    if phase == "CONFIGURING":
        r.until(190)
        r.j = replace(r.j, phase=phase, start=r.t)
    original = signal.getsignal(signal.SIGTERM)

    def interrupt(delay):
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    with pytest.raises(InterruptedError):
        r.g.run(interrupt)
    assert signal.getsignal(signal.SIGTERM) == original
    assert r.cancelled == [phase] and not (r.store.root / "lease").exists()


def test_term_before_binding(tmp_path):
    r = Rig(tmp_path)
    def interrupt():
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    with pytest.raises(InterruptedError):
        r.g.exercise(r.cpu, E, interrupt, None)
    assert r.g.closed and not r.cancelled and (r.store.root / "revoked").exists()


def test_losing_guard_never_revokes_winner(tmp_path):
    winner, loser = Rig(tmp_path), Rig(tmp_path)
    winner.bind()
    with pytest.raises(FileExistsError):
        loser.g.exercise(loser.cpu, E, None, None)
    assert winner.store.read("lease")["seq"] == 1
    assert not loser.cancelled


def test_preparation_needs_rows(tmp_path):
    r = Rig(tmp_path)
    rows, states, attempts = r.prior_records()
    r.prior_records = lambda: (rows[:-1], states, attempts)
    with pytest.raises(Refused):
        r.g.prepare(r.cpu, E)
    assert not r.store.root.exists()


def test_lookup_timeout_controller_loss_and_recovery(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.errors = 1
    r.advance(2)
    r.advance(2)
    assert r.g.seq == 2
    r.errors = 2
    r.advance(2)
    with pytest.raises(ConnectionError):
        r.advance(2)
    assert r.cancelled == ["PENDING"]


def test_cancel_controller_unavailable(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.lookup = Mock(side_effect=TimeoutError)
    with pytest.raises(TimeoutError):
        r.g.abort()
    assert (r.store.root / "revoked").exists()
    assert not r.cancelled and not (r.store.root / "lease").exists()


def test_actual_75821_first_boot_and_late_retry(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.until(266)
    r.j = replace(r.j, phase="CONFIGURING", start=r.t)
    r.until(394)
    r.history = [Attempt(0, "1", 128)]
    r.j = replace(r.j, phase="PENDING", original=T+5, restart=1, eligible=T+536)
    with pytest.raises(Refused, match="late"):
        r.advance(2)
    assert r.g.charges[0] == 131 and r.cancelled == ["PENDING"]


def test_late_new_config(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.until(policy.LATEST_CONFIG - 1)
    r.j = replace(r.j, phase="CONFIGURING", start=T+policy.LATEST_CONFIG)
    with pytest.raises(Refused, match="late"):
        r.advance(1)


def test_unproductive_config(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.until(266)
    r.j = replace(r.j, phase="CONFIGURING", start=r.t)
    r.until(policy.ENTRY - policy.STOP_MARGIN - 1)
    with pytest.raises(Refused, match="entry time"):
        r.advance(1)
    assert r.cancelled == ["CONFIGURING"]


@pytest.mark.parametrize("records", [[], [Attempt(0,"A",2)], [Attempt(0,"1",2,True)],
                                     [Attempt(0,"1",0)], [Attempt(0,"1",618)],
                                     [Attempt(0,"1",2), Attempt(0,"2",3)]])
def test_incomplete_or_overbudget_attempts(tmp_path, records):
    r = Rig(tmp_path)
    r.bind()
    r.history = records
    r.j = replace(r.j, restart=1, original=T+5)
    with pytest.raises(Refused):
        r.advance(2)
    assert r.cancelled == ["PENDING"]


def test_no_requeue_after_entry(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.running().claim()
    r.advance(2)
    r.j = replace(r.j, phase="PENDING", restart=1, original=T+5)
    r.history = [Attempt(0, "1", 3)]
    with pytest.raises(Refused):
        r.advance(1)
    assert r.cancelled == ["PENDING"]


@pytest.mark.parametrize("delta", [dict(key="other"), dict(guard="42"), dict(jid="42"),
                                   dict(restart=1), dict(phase="PENDING"), dict(expires=T+300),
                                   dict(deadline=T+1600), dict(seq=0), dict(charge=1200)])
def test_bad_lease(tmp_path, delta):
    r = Rig(tmp_path)
    r.bind()
    host = r.running()
    r.store.put("lease", {**r.store.read("lease"), **delta}, True)
    with pytest.raises(Refused):
        host.claim()
    assert not (r.store.root / "batch").exists()


@pytest.mark.parametrize("failure", ["missing", "corrupt", "expired", "slow", "io", "host-term",
                                     "lost", "blocked", "identity", "late", "child", "abort"])
def test_watch_closes_group(tmp_path, failure, monkeypatch):
    r = Rig(tmp_path)
    r.bind()
    host = r.running()
    child = Child()
    stalled = threading.Event()
    original = guard.bounded
    monkeypatch.setattr(watch, "bounded", lambda fn, *a, **kw: original(fn, *a, timeout=0.15))

    def wait(delay):
        lease = r.store.root / "lease"
        if failure == "missing":
            lease.unlink()
        elif failure == "corrupt":
            lease.write_text('{"payload":{},"digest":"bad"}')
        elif failure == "expired":
            r.t += 4
        elif failure == "slow":
            r.store.read = lambda name: stalled.wait(timeout=2)
        elif failure == "io":
            r.store.read = Mock(side_effect=OSError("NFS"))
        elif failure == "host-term":
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        elif failure == "lost":
            r.t += 6
        elif failure == "blocked":
            child.progress = lambda: stalled.wait(timeout=2)
        elif failure == "identity":
            r.store.put("lease", {**r.store.read("lease"), "guard": "old"}, True)
        elif failure == "late":
            r.t = T+1590
        elif failure == "child":
            child.poll = lambda: 1
        elif failure == "abort":
            r.g.abort()
        r.t += delay

    try:
        with pytest.raises((OSError, Refused)):
            host.supervise(child, wait)
    finally:
        stalled.set()
    assert child.started and child.stopped and not host.finished
    assert not (r.store.root / "pending").exists()
    assert (r.store.root / "revoked").exists()

def test_posix_group(monkeypatch):
    for key, value in (("getpgid", lambda p: p), ("getpgrp", lambda: 22),
                       ("killpg", Mock())):
        monkeypatch.setattr(os, key, value, raising=False)
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    with pytest.raises(Refused):
        watch.Group(Mock(pid=22))
    leader = Mock(pid=33)
    leader.wait.side_effect = [subprocess.TimeoutExpired("worker", 1), 0]
    watch.Group(leader).stop()
    assert [x.args for x in os.killpg.call_args_list] == [(33, signal.SIGTERM), (33, 9)]


def test_cuda_stall_until_walltime(tmp_path, monkeypatch):
    # Simulate a group alive but stuck inside CUDA. No subprocess or GPU.
    r = Rig(tmp_path)
    r.bind()
    host = r.running()
    child = Child()
    child.progress = lambda: ("cuda", None)
    def advance(delay):
        r.advance(delay)
    with pytest.raises(Refused, match="walltime"):
        host.supervise(child, advance)
    assert r.t == r.j.end - policy.STOP_MARGIN
    assert child.stopped and r.cancelled == ["RUNNING"]


@pytest.mark.parametrize("target", ["candidate", "pending"])
def test_failure_during_final_write(tmp_path, target):
    r = Rig(tmp_path)
    r.bind()
    host = r.running()
    child = Child(dict(steps=8, samples=512, verified=True, package=r.w.package_sha,
                       hashes={n:"b"*64 for n in watch.OUTPUTS}))
    put = r.store.put
    def disrupted(name, *args):
        put(name, *args)
        if name == target:
            r.g.abort()
    r.store.put = disrupted
    with pytest.raises(Refused):
        host.supervise(child, r.advance)
    assert child.stopped and not host.finished and not (r.store.root / "terminal").exists()


@pytest.fixture(scope="module")
def archive():
    pinned = json.loads(PIN.read_text()) if PIN.exists() else None
    ref = pinned["guard"] if pinned else "HEAD"
    data, report = package.assemble(ref)
    assert report["tar_sha256"] == package.sha(data)
    assert (data, report) == package.assemble(ref)
    if pinned:
        assert pinned == report
    for path in package.CURRENT:
        assert package.sha((ROOT/path).read_bytes()) == report["files"][path]
    return data, report


def unpack(archive, code):
    data, report = archive
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        assert all(m.isfile() and m.mode == 0o644 and not m.name.endswith(".sbatch")
                   for m in tar.getmembers())
        tar.extractall(code, filter="data")
    package.verify_tree(code, report)
    return report


def test_denied_and_reproducible(archive, tmp_path):
    with pytest.raises(SystemExit, match="DENIED"):
        runpy.run_module("hpc.if8_window", run_name="__main__")
    report = unpack(archive, tmp_path)
    train = tmp_path / "cascade/train.py"
    assert train.read_bytes() == package.git("cat-file", "blob", package.SEED_FIX+":cascade/train.py")
    assert report["files"]["cascade/train.py"] != package.sha((ROOT / "cascade/train.py").read_bytes())
    assert not (tmp_path / "hpc/if8_guard.py").exists()
    train.write_text("other")
    with pytest.raises(ValueError, match="Modified"):
        package.verify_tree(tmp_path, report)
    (tmp_path / "extra.py").touch()
    with pytest.raises(ValueError, match="Unexpected"):
        package.verify_tree(tmp_path, report)


class LocalPayload:
    simulated = True

    def __init__(self, code, out):
        self.batch = ModuleType("frozen_if8")
        src = (code / "hpc/if8_batch.py").read_bytes()
        modules = {}
        for name in ("cascade.provenance", "hpc.summarize"):
            path = code / (name.replace(".", "/") + ".py")
            module = modules[name] = ModuleType(name)
            module.__file__ = str(path)
            exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
        with patch.dict(sys.modules, modules):
            exec(compile(src, "frozen_if8.py", "exec"), self.batch.__dict__)
        self.batch.preflight = lambda: "pinned"
        self.out, self.events = out, []
        self.fixture = runpy.run_path(str(ROOT / "tests/test_if8_batch.py"))

    def enter(self, stage):
        self.events.append(stage)

    def container(self):
        assert self.events[-1] == "container"

    def probe(self):
        assert self.events[-1] == "cuda"

    def training(self, args):
        for key, value in (("seed", "100"), ("steps","8"), ("save-steps","8"), ("k","1"),
                           ("batch","8"), ("length","2048"), ("stage","G0"), ("domain","if"),
                           ("learning-rate","1e-5"), ("microbatch","2"), ("vllm-memory","0.30")):
            assert args[args.index("--"+key)+1] == value
        assert "--resume" not in args and "--full" not in args
        out = self.out
        (out / "run.json").write_text(json.dumps(self.batch.SPEC))
        state = out / "checkpoint-8"
        state.mkdir()
        for name in watch.MEMBERS:
            (state / name).write_bytes(b"fixture")
        (state / "trainer_state.json").write_text('{"global_step":8,"save_steps":8}')
        (state / "adapter_config.json").write_text('{"r":64}')
        for i in range(8):
            m = self.fixture["metric"]()
            m.update(step=i+1, rollout=i+1, generation_policy_step=i, reuse=1, learning_rate=i*1e-6,
                     active_groups=8, dapo_tokens=512, is_capped_fraction=0, clip_fraction=0,
                     ppo_ratio_mean=1, sampling_abs_logp_gap=0, is_correction_mean=1,
                     reference_post_update_verified=i>1, generation_seconds=15, peak_memory_bytes=999)
            m["completions/clipped_ratio"] = 0
            for j, group in enumerate(m["groups"]):
                gid = 8*i+j
                group.update(prompt_id=gid, group_id=gid, exposure_ids=list(range(gid*8, gid*8+8)))
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(m)+"\n")
            with (out / "reward_samples.jsonl").open("a") as f:
                for sid in range(i*64, (i+1)*64):
                    row = self.fixture["sample"](sid)
                    row.update(step=i+1, first_exposure_step=i+1, sample=sid%64,
                               rollout=i+1, prompt=f"Give a comma-free greeting to guest {sid//8}.")
                    f.write(json.dumps(row)+"\n")
            yield Reading(i+1, perf_counter_ns(), i+1, 31000)

def test_requeue_then_eight_steps_dual_terminal(archive, tmp_path, monkeypatch):
    code, out = tmp_path/"code", tmp_path/"out"
    report = unpack(archive, code)
    r = Rig(tmp_path, report["tar_sha256"])
    r.bind()
    r.until(190)
    r.j = replace(r.j, phase="CONFIGURING", start=r.t)
    r.until(210)
    r.history = [Attempt(0, "333", 20)] * 2
    r.j = replace(r.j, restart=1, phase="PENDING", original=T+5, submit=T+212, eligible=T+218)
    r.advance(2)
    assert r.g.charges == {0:23}
    host = r.running(225)
    monkeypatch.setenv("SLURM_JOB_ID", r.j.jid)
    backend = LocalPayload(code, out)
    child = Child()
    def step():
        child.index += 1
        if child.index == 3:
            child.result = payload.exercise(backend, host, code, report, out)
        return watch.STAGES[child.index], child.result
    child.progress = step
    host.supervise(child, r.advance)
    assert not child.stopped and host.finished
    assert not (out / "if8.json").exists() and tuple(backend.events) == watch.STAGES
    assert len((out / "reward_samples.jsonl").read_text().splitlines()) == 512
    assert len((out / "audit50.jsonl").read_text().splitlines()) == 50
    with pytest.raises(FileExistsError):
        Watch(r.w, r.j, r.store, r.now).claim()
    with pytest.raises(Refused):
        r.verify(out)
    verdict = r.done(out)
    assert verdict["terminal_verified"] and verdict["seconds"] == 30
    assert verdict["conservative_seconds"] == 33
    admission = r.store.root / "admission"
    original_entry = admission.read_bytes()
    admission.unlink()
    with pytest.raises(FileNotFoundError):
        r.verify(out)
    admission.write_bytes(original_entry)
    assert r.g.closed and not r.cancelled and not (r.store.root / "lease").exists()
    with pytest.raises(Refused):
        watch.reconcile(r.store, r.w, replace(r.cpu, phase="CANCELLED"), r.j, [], out)
    with pytest.raises(Refused):
        watch.reconcile(r.store, r.w, r.cpu, r.j, r.history+[Attempt(1,"999",1801,True)], out)
    for name in ("reward_samples.jsonl", "checkpoint-8/optimizer.pt"):
        path = out/name
        original = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(Refused, match="changed"):
            r.verify(out)
        path.write_bytes(original)
    (r.store.root / "pulse-3").unlink()
    with pytest.raises(FileNotFoundError):
        r.verify(out)

@pytest.mark.parametrize("stage", ["preflight", "training", "checkpoint"])
def test_secondary_phase_gates(archive, tmp_path, stage):
    code, out = tmp_path/"code", tmp_path/"out"
    report = unpack(archive, code)
    r = Rig(tmp_path, report["tar_sha256"])
    r.bind()
    host = r.running()
    host.claim()
    backend = LocalPayload(code, out)
    enter = backend.enter
    def revoke_here(name):
        enter(name)
        if name == stage:
            r.g.abort()
    backend.enter = revoke_here
    # A synchronous revocation at the handoff has to prevent the next action.
    with pytest.raises(Refused):
        payload.exercise(backend, host, code, report, out)
    assert backend.events[-1] == stage
    assert not (r.store.root / "pending").exists()


def test_guard_timeout_and_revocation_io(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.store.revoke = Mock(side_effect=OSError("NFS failure"))
    r.t += 8
    with pytest.raises(OSError):
        r.g.tick()
    assert r.cancelled == ["PENDING"]


def test_replay_of_previously_run_job(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.running()
    r.j = replace(r.j, restart=1, phase="PENDING", original=T+5)
    with pytest.raises(Refused, match="after RUNNING"):
        r.advance(1)


def test_early_batch_and_deadline(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    for change in (dict(gpus=2), dict(nodes=2), dict(limit=1081), dict(deadline=T+1591)):
        with pytest.raises(Refused):
            r.w.binding(replace(r.j, **change), T+5, r.t)
    r.j = replace(r.j, start=r.t, phase="RUNNING", end=r.t+1080)
    with pytest.raises(Refused):
        r.g.tick()
    assert r.cancelled == ["RUNNING"]


def test_stop_before_late_work(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.until(190)
    r.j = replace(r.j, start=r.t, phase="RUNNING", end=r.t+1080)
    r.g.tick()
    host = Watch(r.w, r.j, r.store, r.now)
    r.t = T+418
    old = r.store.read("lease")
    r.store.put("lease", {**old, "issued":r.t, "expires":r.t+8}, True)
    with pytest.raises(Refused, match="Late GPU entry"):
        host.claim()

def test_insufficient_remaining_walltime_at_guard(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.until(190)
    r.j = replace(r.j, phase="CONFIGURING", start=r.t)
    r.until(1270 - policy.STOP_MARGIN - E.projected_seconds)
    r.j = replace(r.j, phase="RUNNING", end=T+1270)
    with pytest.raises(Refused, match="remaining runtime"):
        r.g.tick()
    assert r.cancelled == ["RUNNING"]


def test_insufficient_remaining_walltime_at_host(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.until(190)
    r.j = replace(r.j, phase="CONFIGURING", start=r.t)
    r.until(1270 - policy.STOP_MARGIN - E.projected_seconds - 1)
    r.j = replace(r.j, phase="RUNNING", end=T+1270)
    r.g.tick()
    r.t += 1
    with pytest.raises(Refused, match="Too little time"):
        Watch(r.w, r.j, r.store, r.now).claim()
    assert not (r.store.root / "batch").exists()


def test_watcher_shutdown_if_start_or_query_hangs(monkeypatch, tmp_path):
    r = Rig(tmp_path)
    r.bind()
    host = r.running()
    child = Child()
    blocked = threading.Event()
    original = guard.bounded
    def fast(fn, *args, **kwargs):
        return original(fn, *args, timeout=0.15)
    monkeypatch.setattr(watch, "bounded", fast)
    monkeypatch.setattr(guard, "bounded", fast)
    child.start = lambda: blocked.wait(timeout=2)
    r.snapshot = lambda identity: blocked.wait(timeout=2)
    try:
        with pytest.raises(TimeoutError):
            host.supervise(child, r.advance)
        assert child.stopped
        r.advance(2)
        with pytest.raises(TimeoutError):
            r.advance(2)
    finally:
        blocked.set()
    assert r.cancelled == ["RUNNING"]

def test_postwrite_error_cannot_be_countersigned(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    host = r.running()
    child = Child(dict(steps=8, samples=512, verified=True, package=r.w.package_sha,
                       hashes={n:"b"*64 for n in watch.OUTPUTS}))
    put = r.store.put
    def delayed(name, *args):
        put(name, *args)
        if name == "pending":
            raise TimeoutError("NFS acknowledgement lost")
    r.store.put = delayed
    with pytest.raises(TimeoutError):
        host.supervise(child, r.advance)
    assert child.stopped and (r.store.root / "pending").exists()
    assert not (r.store.root / "lease").exists()
    r.j = replace(r.j, phase="COMPLETED", end=r.t)
    with pytest.raises(Refused, match="Revoked"):
        r.advance(1)
    assert not (r.store.root / "terminal").exists()

# Real elapsed time, local-only child. The launcher deliberately accepts no executable argument.
class ProcessFixture:
    simulated = True

    def __init__(self, code):
        self.code = code
        self.process = None

    def spawn(self):
        # A Windows venv redirector is a second process. Start the exact interpreter
        # directly so the journal PID is also the only process under observation.
        exe = sys._base_executable if os.name == "nt" else sys.executable
        self.process = subprocess.Popen(
            [exe, "-I", "-B", str(self.code/"tests/if8_fake_process.py"), sysconfig.get_path("purelib")],
            cwd=self.code.parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            start_new_session=os.name == "posix",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        return self.process

    def leaf(self, leader):
        from types import SimpleNamespace
        def stop():
            (self.code.parent/"stop-fixture").touch()
            try:
                leader.wait(timeout=policy.TERM_GRACE)
            except subprocess.TimeoutExpired:
                leader.kill()
                leader.wait(timeout=policy.KILL_WAIT)
        return SimpleNamespace(leader=leader, poll=leader.poll, stop=stop)


@pytest.mark.parametrize("mode", ["healthy", "revoke", "no-heartbeat", "die", "storage",
                                  "startup","writing","query","gap"])
def test_real_elapsed_private_child(archive, tmp_path, mode):
    import time
    from dataclasses import asdict
    from hpc.if8_window.journal import JournalChild
    code = tmp_path/"code"
    report = unpack(archive, code)
    r = Rig(tmp_path, report["tar_sha256"])
    r.bind()
    host = r.running()
    base, epoch_start = r.t, time.monotonic()
    def now():
        return base + time.monotonic() - epoch_start
    host.now = r.g.now = now
    r.store.put("synthetic", dict(cpu=asdict(r.cpu), gpu=asdict(r.j), report=report,
                                  created=r.w.created, base=base, epoch=epoch_start,
                                  mode="interrupt" if mode in {"revoke","no-heartbeat","storage"} else mode))
    fixture = ProcessFixture(code)
    child = JournalChild(r.store, host.key, fixture)
    done = threading.Event()
    injected = threading.Event()
    faults, observations = [], []
    original = host.inspect
    def inspect(**kwargs):
        t = original(**kwargs)
        observations.append((t, watch.STAGES[host.phase]))
        return t
    host.inspect = inspect

    def heartbeat():
        try:
            while not done.wait(.25):
                if mode not in {"healthy","die","gap","query"} and (r.store.root/"in-training").exists():
                    if mode in {"revoke","startup","writing"}:
                        r.g.abort()
                    if mode == "storage":
                        (r.store.root/"lease").write_text("corrupt storage")
                    injected.set()
                    return
                r.g.tick()
        except (Refused, OSError) as exc:
            if not (isinstance(exc, Refused) and str(exc) == "Revoked"
                    and (r.store.root/"revoked").exists()):
                faults.append(exc)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        if mode == "healthy":
            host.supervise(child)
        else:
            with pytest.raises((ValueError, OSError)) as caught:
                host.supervise(child)
            message = str(caught.value)
            if mode == "die":
                assert fixture.process.returncode == 23 and "Child failed" in message
            elif mode in {"query","gap"}:
                assert fixture.process.returncode == 25
                failure = r.store.record("failure")
                assert failure["closed"]
                assert ("Blocked operation" if mode=="query" else "delayed observation") in failure["reason"]
            else:
                assert injected.is_set(), faults
                if mode == "no-heartbeat":
                    assert "Expired" in message and now() - base >= guard.TTL - policy.SKEW
            assert child.stopped and not host.finished
            assert not (tmp_path/"out/draft.json").exists()
            if mode == "writing":
                assert (tmp_path/"out/staged-draft.json").exists()
            assert not (r.store.root/"pending").exists() and not (r.store.root/"terminal").exists()
    finally:
        done.set()
        thread.join(timeout=3)
        if fixture.process is not None and fixture.process.poll() is None:
            child.stop()
    assert not thread.is_alive() and not faults and fixture.process.poll() is not None
    assert r.store.record("in-training") == dict(pid=fixture.process.pid)
    assert fixture.process.pid != os.getpid()
    if mode == "healthy":
        assert now() - base > 6
        assert max(b[0]-a[0] for a,b in zip(observations, observations[1:])) <= 5
        assert len({int(t) for t,s in observations if s == "training"}) >= 3
        assert child.index == len(watch.STAGES)
        r.t = int(now())+1
        r.g.now = r.now
        assert r.done(tmp_path/"out")["terminal_verified"]
    else:
        assert (r.store.root/"revoked").exists()
        assert not (r.store.root/"lease").exists()
