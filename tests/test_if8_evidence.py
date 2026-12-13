"""Pure decoders, failure injection, and packaged synthetic end-to-end checks."""
import json
import os
import shutil
import threading
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from hpc.if8_window import guard, journal, package, payload, policy, replay, telemetry, watch
from hpc.if8_window.policy import Refused
from hpc.if8_window.replay import Response
from test_if8_window import CPU_JOB, E, ROOT, T, Child, LocalPayload, Rig, archive, unpack


def test_legacy_tar_unchanged():
    old = json.loads((ROOT / "docs/g0/if8-window-manifest.json").read_bytes())
    data, report = package.assemble(old["guard"])
    assert package.sha(data) == "955b2edcb6a41fa883d1818c763dd837c6520db0f7bc8f4ebc85c2303e28c7d0"
    assert old == report and report["frozen"] == package.FROZEN
    assert package.assemble("87f2e8b") == (data, report)


def test_disclosure_and_stop_math():
    assert E.cpu_reclaim_seconds is None and E.timing_basis == "first-run scenario"
    assert policy.STOP_MARGIN == 16 and policy.STOP_TIMEOUT == 7
    assert policy.LATEST_CONFIG == 274
    for estimate in (640, 902, 933):
        policy.risks(replace(E, projected_seconds=estimate))
    for label in E.disclosed:
        with pytest.raises(Refused):
            policy.risks(replace(E, disclosed=E.disclosed-{label}))
    policy.risks(replace(E, timing_basis="measured IF8", disclosed=E.disclosed-{"unmeasured IF8"}))
    with pytest.raises(SystemExit, match="DENIED"):
        import runpy
        runpy.run_module("hpc.if8_window", run_name="__main__")


def test_usage_variants_and_repeat_step():
    cover = telemetry.Coverage(1)
    for seq, step in enumerate((0,1,1,2,3,4,5,6,7,8,8), 1):
        cover.add(telemetry.Reading(seq, seq+1, step, 36864 if seq == 3 else 30000), step)
    result = cover.finish(13)
    assert result["count"] == 11 and result["peak_mib"] == 36864


@pytest.mark.parametrize("change", [
    dict(seq=1), dict(seq=3), dict(seq=True), dict(monotonic_ns=2), dict(monotonic_ns=1),
    dict(monotonic_ns=telemetry.GAP_NS+3), dict(completed=0), dict(completed=3), dict(completed=True),
    dict(used_mib=0), dict(used_mib=-1), dict(used_mib=36865), dict(used_mib=True),
    dict(used_mib="31000"), dict(used_mib=float("nan")), dict(used_mib=float("inf")),
    dict(unit="bytes"), dict(unit="MB")])
def test_bad_device_observation(change):
    cover = telemetry.Coverage(1)
    cover.add(telemetry.Reading(1,2,1,31000), 1)
    with pytest.raises(Refused):
        cover.add(replace(telemetry.Reading(2,3,2,31000), **change), 2)


@pytest.fixture(scope="module")
def sample_run(archive, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("window_sample")
    code, out = tmp/"code", tmp/"out"
    report = unpack(archive, code)
    rig = Rig(tmp, report["tar_sha256"])
    rig.bind()
    host = rig.running()
    host.claim()
    from unittest.mock import patch
    with patch.dict(os.environ, SLURM_JOB_ID=rig.j.jid):
        result = payload.exercise(LocalPayload(code, out), host, code, report, out)
    watch.verify_outputs(out, result, rig.j.jid)
    return out, result


@pytest.mark.parametrize("field", ["prompt", "sample", "rollout", "prompt_id", "step", "reward",
                                  "completion", "target", "first_exposure_step", "group_id", "exposure_id"])
def test_audit_fields_required(sample_run, field):
    out, _ = sample_run
    records = list(telemetry.rows(out/"reward_samples.jsonl"))
    del records[501][field]
    with pytest.raises(Refused):
        telemetry.audit(records, list(telemetry.rows(out/"metrics.jsonl")))


@pytest.mark.parametrize("mutation", ["skip", "same", "end", "monotonic", "unit", "sparse",
                                      "empty", "zero", "nan", "high", "gap", "wrong-peak",
                                      "peak-fake", "group", "duplicate", "constraint", "metric"])
def test_terminal_replay_even_if_hash_regenerated(tmp_path, sample_run, mutation):
    original, result = sample_run
    copy = deepcopy(result)
    out = tmp_path/"changed"
    shutil.copytree(original, out)
    name = telemetry.LOG
    reads = list(telemetry.rows(out/name))
    if mutation == "skip":
        reads[3]["completed"] = 5
    elif mutation == "same":
        reads[3] = reads[2]
    elif mutation == "end":
        reads.pop()
    elif mutation == "monotonic":
        reads[5]["monotonic_ns"] = reads[4]["monotonic_ns"]
    elif mutation == "unit":
        reads[4]["unit"] = "GB"
    elif mutation == "gap":
        copy["device"]["end_ns"] += telemetry.GAP_NS+1
    elif mutation == "sparse":
        reads = reads[:1]
    elif mutation == "empty":
        reads = []
    elif mutation in ("zero", "nan", "high"):
        reads[4]["used_mib"] = {"zero":0,"nan":float("nan"),"high":36865}[mutation]
    elif mutation == "wrong-peak":
        name = "draft.json"
        draft = json.loads((out/name).read_bytes())
        draft["job_peak_mib"] = 0
        reads = [draft]
    elif mutation == "peak-fake":
        copy["device"]["peak_mib"] = 32000
    elif mutation == "metric":
        name = "metrics.jsonl"
        reads = list(telemetry.rows(out/name))
        reads[6]["groups"][2]["exposure_ids"][3] = 1
    else:
        name = "reward_samples.jsonl"
        reads = list(telemetry.rows(out/name))
        if mutation == "duplicate":
            for r in reads[16:24]:
                r["prompt_id"] = 0
        elif mutation == "group":
            reads[321]["prompt"] += "changed"
        else:
            reads[223]["target"] = "{}"
    data = "".join(json.dumps(r)+"\n" for r in reads).encode()
    (out/name).write_bytes(data)
    if package.sha(data) != copy["hashes"][name]:
        with pytest.raises(Refused, match="Output changed"):
            watch.verify_outputs(out, copy, "101")
    copy["hashes"][name] = package.sha(data)
    with pytest.raises(Refused):
        watch.verify_outputs(out, copy, "101")

def control(j):
    def ts(t):
        return policy.stamp(t).split("+")[0] if t else "Unknown"
    result = dict(JobId=j.jid, UserId=f"{j.user}(1)", Account=j.account, Partition=j.partition,
                  JobName=j.name, SubmitTime=ts(j.submit), Restarts=j.restart, JobState=j.phase,
                  StartTime=ts(j.start), EndTime=ts(j.end), EligibleTime=ts(j.eligible),
                  Deadline=ts(j.deadline), NumNodes=j.nodes, ReqTRES="cpu=1,gres/gpu="+str(j.gpus),
                  TimeLimit=f"00:{j.limit//60:02}:00")
    return Response(" ".join(f"{k}={v}" for k,v in result.items()), "UTC")


def test_utc_replay_guard_and_ledger(tmp_path):
    r = Rig(tmp_path)
    scheduler = replay.Replay(ROOT, r.store, control(r.cpu), control(r.j))
    assert replay.job(scheduler.cpu) == r.cpu
    assert replay.job(scheduler.gpu) == r.j
    assert replay.utc("2026-12-12T18:58:00-05:00") == T
    assert replay.utc("2026-12-13T00:24:30") == T+1590
    assert replay.share(Response(f"{policy.ACCOUNT}|alice|gres/gpu=18000|gres/gpu=865|gres/gpu=23",
                                 "UTC"), "alice") == (18000,865,23)
    assert replay.personal_queue(Response(f"100|alice|{policy.ACCOUNT}|RUNNING", "UTC"),"alice") == ("100",)
    r.g.scheduler = scheduler
    r.bind()
    risk = r.store.read("risk")
    assert risk["basis"] == "first-run scenario" and risk["cpu_reclaim_seconds"] is None
    assert risk["reserve_seconds"] == 1800 and "unmeasured IF8" in risk["disclosed"]
    r.g.abort()
    assert scheduler.cancelled == [r.j.identity()]


@pytest.mark.parametrize("broken", ["duplicate", "foreign", "tz", "bad-time", "offline"])
def test_bad_controller_response(tmp_path, broken):
    r = Rig(tmp_path)
    good = control(r.j)
    attempted = {"duplicate":replace(good, text=good.text+" JobId=9"),
                 "foreign":replace(good, text=good.text.replace("alice","other")),
                 "tz":replace(good, tz="EST"),
                 "bad-time":replace(good, text=good.text.replace("2026-12-12T23:58:05","Unknown")),
                 "offline":replace(good, status=1)}[broken]
    scheduler = replay.Replay(ROOT, r.store, control(r.cpu), good)
    scheduler.gpu = attempted
    with pytest.raises(Refused):
        scheduler.cancel_if_same(r.j.identity())
    assert not scheduler.cancelled


def test_attempt_parser(tmp_path):
    rig = Rig(tmp_path)
    identity = rig.j.identity()
    def row(jid, db, n, status, submit, start, end):
        label = "|".join(("alice",policy.ACCOUNT,policy.GPU,rig.w.tag))
        return (f"{jid}|{db}|{n}|{label}|{policy.stamp(T+submit)}|{status}|{end-start}|"
                f"{policy.stamp(T+start)}|{policy.stamp(T+end)}|gres/gpu=1")
    first = row("101", 555, 0, "REQUEUED", 5, 190, 206)
    last = row("101", 666, 1, "COMPLETED", 212, 215, 250)
    step = row("101.batch", 666, 1, "COMPLETED", 212, 219, 250)
    capture = Response("\n".join([first,first,last,step]), "UTC")
    assert replay.allocations(capture, identity, terminal=True) == [
        guard.Attempt(0, "555",16), guard.Attempt(1, "666",35,True)]
    for bad in ([last,step], [first,last], [first,first.replace("555","556"),last,step],
                [first,last,step.replace("666","555")], [first,last,step.replace("alice","bob")],
                [first,last,step.replace("|666|1|", "|666|0|")],
                [first,last.replace("COMPLETED","REQUEUED"),step], [first,last,step,step]):
        with pytest.raises(Refused):
            replay.allocations(Response("\n".join(bad),"UTC"), identity, terminal=True)


@pytest.mark.parametrize("file", ["docs/g0/window-gpu.psv", "docs/g0/window-account.txt",
                                  "docs/plan/e0-attempts.csv"])
def test_changed_previous_evidence(tmp_path, file):
    for path in ("docs/g0/window-gpu.psv", "docs/g0/window-account.txt", "docs/plan/e0-attempts.csv"):
        (tmp_path/path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT/path, tmp_path/path)
    assert policy.baseline(tmp_path) == (7523,6376)
    (tmp_path/file).write_bytes((tmp_path/file).read_bytes().replace(b"74989", b"74988", 1))
    with pytest.raises(Refused):
        policy.baseline(tmp_path)


def test_late_writer_removes_lease_after_revoke(tmp_path, monkeypatch):
    store = guard.Store(tmp_path)
    store.reserve()
    ready, resume = threading.Event(), threading.Event()
    # Pause the same publication on Windows and POSIX, then perform the
    # actual OS rename after the revocation marker has been written.
    original = guard._replace_lease
    def delayed(src, dst):
        assert src == store.root/"lease.part" and dst == store.root/"lease"
        ready.set()
        assert resume.wait(3)
        return original(src,dst)
    monkeypatch.setattr(guard, "_replace_lease", delayed)
    errors = []
    def write():
        try:
            store.put("lease", {"key":"test"}, True)
        except Refused as e:
            errors.append(str(e))
    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    try:
        assert ready.wait(2)
        store.revoke()
    finally:
        resume.set()
        writer.join(3)
    assert not writer.is_alive() and (store.root/"revoked").exists()
    assert errors == ["Revoked"] and not (store.root/"lease").exists()
    assert not (store.root/"lease.part").exists()


def test_private_progress_and_cancelled_start(tmp_path):
    store = guard.Store(tmp_path)
    store.reserve()
    p = journal.Publisher(store, "parent")
    with pytest.raises(Refused):
        p.publish("training")
    p.publish("container")
    fake = Mock(simulated=True)
    child = journal.JournalChild(store, "another", fake)
    child.group = Mock()
    child.group.leader.pid = os.getpid()
    with pytest.raises(Refused, match="Journal mismatch"):
        child.progress()
    child.stop()
    with pytest.raises(Refused):
        child.start()
    fake.spawn.assert_not_called()

@pytest.mark.parametrize("mode", ["missing","first-only","reused","interrupted","wrong-step","over","at-limit"])
def test_live_stream_checks_with_synthetic_rows(archive, tmp_path, mode, monkeypatch):
    code, out = tmp_path/"code", tmp_path/"out"
    report = unpack(archive, code)
    rig = Rig(tmp_path, report["tar_sha256"])
    rig.bind()
    host = rig.running()
    host.claim()
    monkeypatch.setenv("SLURM_JOB_ID", rig.j.jid)
    backend = LocalPayload(code, out)
    produce = backend.training
    def events(args):
        for i, event in enumerate(produce(args)):
            if i == 0:
                first = event
            if mode == "missing" or (mode == "first-only" and i) or (mode == "interrupted" and i == 7):
                continue
            if mode == "reused":
                yield first
            elif mode == "wrong-step" and i == 4:
                yield replace(event, completed=i)
            elif mode in {"over","at-limit"} and i == 4:
                yield replace(event, used_mib=36865 if mode=="over" else 36864)
            else:
                yield event
    backend.training = events
    if mode == "at-limit":
        result = payload.exercise(backend, host, code, report, out)
        assert result["device"]["peak_mib"] == 36864
        watch.verify_outputs(out, result, rig.j.jid)
    else:
        with pytest.raises(Refused):
            payload.exercise(backend, host, code, report, out)
        assert not (out/"draft.json").exists()


def test_timeout_race_closes_late_handle(tmp_path, monkeypatch):
    release, entered = threading.Event(), threading.Event()
    fixture = Mock(simulated=True)
    group = Mock()
    fixture.leaf.return_value = group
    monkeypatch.setattr(journal, "Group", lambda leader: group)
    def late():
        entered.set()
        assert release.wait(timeout=2)
        return Mock()
    fixture.spawn = late
    child = journal.JournalChild(guard.Store(tmp_path), "key", fixture)
    starter = threading.Thread(target=child.start, daemon=True)
    starter.start()
    try:
        assert entered.wait(timeout=2)
        child.stop()
    finally:
        release.set()
        starter.join(3)
    group.stop.assert_called_once()
    assert child.group is None and not starter.is_alive()
