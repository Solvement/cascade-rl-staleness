"""Interface-level regressions. Local recordings and harmless child groups only."""
import json
import os
import shutil
import signal
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hpc.if8_window import accounting, artifacts, collector, guard, package, policy, replay
from hpc.if8_window import runtime, telemetry, watch
from hpc.if8_window.policy import ACCOUNT, GPU, Refused
from hpc.if8_window.replay import Response
from test_if8_evidence import control
from test_if8_window import E, T, CPU_JOB, ROOT, LocalPayload, Rig, archive, unpack

PORTAL = replace(CPU_JOB, jid="99", name="ood-jupyter", submit=T-95, start=T-60, end=T+1860)
PAIR = (PORTAL.jid, PORTAL.submit)
QUEUE = f"99|alice|{ACCOUNT}|RUNNING\n100|alice|{ACCOUNT}|RUNNING\n"
Q = replace(E, queue=("99","100"), queue_raw=QUEUE, queue_jobs=(PORTAL,CPU_JOB), portal=PAIR)


def test_full_queue_and_binding(tmp_path):
    rig = Rig(tmp_path)
    raw = (ROOT / "docs/g0/window-gpu.psv").read_text()
    frames = []
    def add(argv, answer):
        frames.append((collector.Read(argv), Response(answer, "UTC"), 0.02))
    add(("squeue","-h","-u","alice","-o","%i|%u|%a|%T"), QUEUE)
    for j in (PORTAL, CPU_JOB):
        add(("scontrol","show","job","-o", j.jid), control(j).text)
    add(("sshare","-u","alice","-A",ACCOUNT,"-Pn","-o","Account,User,GrpTRESMins,GrpTRESRaw,TRESRunMins"),
        f"{ACCOUNT}|alice|gres/gpu=18000|gres/gpu=865|gres/gpu=23")
    args = ("sacct","-D","-nP","-u","alice","-A",ACCOUNT,"-S",collector.BASE)
    add((*args,"--partition="+GPU,"-o",",".join(accounting.COLUMNS.split(",")[:11])),raw)
    add((*args,"-X","-j","74986,75819","-o","JobID,State"), "74986|COMPLETED\n75819|CANCELLED by 0")
    for j in (CPU_JOB, rig.j, rig.j, rig.j):
        add(("scontrol","show","job","-o",j.jid),control(j).text)
    tape = collector.Tape(frames)
    source = collector.Collector(rig.w,rig.store,ROOT,tape,PAIR)
    evidence = source.evidence(E)
    assert evidence == Q
    rig.g.scheduler = source
    rig.g.prepare(CPU_JOB,evidence)
    assert rig.store.read("risk")["queue"] == QUEUE
    assert rig.store.read("risk")["identities"][0] == asdict(PORTAL)
    rig.t = T+10
    source.attach(rig.j,T+5,rig.t)
    rig.g.bind(rig.j,T+5)
    rig.g.tick()
    rig.g.abort()
    assert not tape.frames and source.cancelled == [rig.j.identity()]
    assert all(call.tz=="UTC" and call.timeout < 1 for call in tape.reads)
    assert all(call.args[0] in ("scontrol","sacct","squeue","sshare") for call in tape.reads)


@pytest.mark.parametrize("bad", [
    dict(user="other"), dict(account="other"), dict(jid="88"), dict(name="other"),
    dict(partition=GPU), dict(gpus=1), dict(restart=1), dict(submit=T-90), dict(submit=0),
    dict(phase="PENDING"), dict(nodes=2), dict(end=T), dict(original=T-100)])
def test_never_ignore_a_different_job(bad):
    with pytest.raises(Refused):
        policy.preconditions(replace(Q, queue_jobs=(replace(PORTAL,**bad),CPU_JOB)), "alice","100", T)


@pytest.mark.parametrize("change", [dict(queue_raw=""),dict(portal=None),dict(queue=("99","100","98")),
                                     dict(queue_raw=QUEUE+"98|alice|other|PENDING"),
                                     dict(queue_jobs=(CPU_JOB,)),dict(queue_raw=QUEUE.replace("alice",""))])
def test_no_filter(change):
    with pytest.raises(Refused):
        policy.preconditions(replace(Q,**change),"alice","100", T)


@pytest.mark.parametrize("reply", [None, Response("", "UTC"),Response("101\n102","UTC"),
                                    Response("101;foreign","UTC"),Response("101","UTC",1),
                                    Response("101;burst;fail","UTC")])
def test_lost_or_ambiguous_response(reply):
    receipt = collector.Receipt("burst")
    with pytest.raises(Refused):
        receipt.parse(reply)
    with pytest.raises(Refused, match="reconcile only"):
        receipt.parse(Response("101","UTC"))


def test_parse_only():
    assert collector.Receipt("burst").parse(Response("101;burst\n","UTC")) == "101"
    q = collector.Read(("squeue",))
    with pytest.raises(TimeoutError):
        collector.Tape([(q,Response("old","UTC"),2)]).read(q)
    with pytest.raises(Refused):
        collector.Tape([]).read(collector.Read(("sbatch",)))


@pytest.mark.parametrize("tres", ["gres/gpu=1","gres/gpu:a100=1","gres/gpu=1,gres/gpu:a100=1"])
def test_control_realistic_tres(tmp_path,tres):
    r = Rig(tmp_path)
    answer = control(r.j).text.replace("gres/gpu=1",tres)
    answer += " AllocTRES= Reason=BeginTime Comment=words with spaces NodeList= Requeue=1"
    assert replay.job(Response(answer,"UTC")) == r.j


@pytest.mark.parametrize("bad", ["gres/gpu:a100=2,gres/gpu=1","gres/gpu:l4=1",
                                  "gres/gpu=1,gres/gpu=1","gres/gpu=none",""])
def test_controller_bad_tres(bad):
    with pytest.raises(ValueError):
        replay.gpu_amount(bad,"gres/gpu")


def test_unchanged_bill():
    history = accounting.decode(Response((ROOT/"docs/g0/window-gpu.psv").read_text(), "UTC"))
    assert len(history) == 73 and sum(r.assigned for r in history) == 61
    assert sum(r.elapsed for r in history) == 7269
    assert [(r.jid,r.elapsed) for r in history if r.successful] == [("74165",510)]
    assert [(r.jid,r.batch) for r in history if r.unpriced] == [("74419","CANCELLED")]
    assert next(r for r in history if r.jid == "74989").batch == "FAILED"
    group = [r for r in history if r.jid == "75821"]
    assert len(group) == 10 and sum(r.elapsed for r in group)==928
    assert group[-1].stage == "unallocated" and all(not r.batch for r in group)


def pair(r, state="COMPLETED", batch="COMPLETED", delay=1, code="0:0"):
    ts = policy.stamp
    a = (f"101|333|0|{state}|{ts(T+190)}|{ts(T+230)}|40|b-19-1|{code}||gres/gpu:a100=1"
         f"|alice|{ACCOUNT}|{GPU}|{r.w.tag}|{ts(T+5)}")
    b = (f"101.batch|333||{batch}|{ts(T+193)}|{ts(T+230+delay)}|{37+delay}|b-19-1|0:0|||||||")
    return Response(a+"\n"+b, "UTC")


def test_accounting_parent_and_empty_columns(tmp_path):
    r = Rig(tmp_path)
    report = pair(r, delay=2)
    assert accounting.completed(report, r.j.identity()) == [guard.Attempt(0,"333",40,True)]
    for bad in [pair(r,delay=3),replace(report,text=report.text.replace("101.batch","102.batch")),
                replace(report,text=report.text.replace("batch|333","batch|334")),
                replace(report,text=report.text.replace("|||","|||other",1))]:
        with pytest.raises(ValueError):
            accounting.completed(bad,r.j.identity())


@pytest.mark.parametrize("state", ["FAILED","NODE_FAIL","OUT_OF_MEMORY","CANCELLED by 0","REQUEUED"])
def test_failed_batch_is_billed_once_not_accepted(tmp_path,state):
    r = Rig(tmp_path)
    report = pair(r,state=state,batch="FAILED")
    bill, = accounting.decode(report,r.j.identity())
    assert bill.elapsed == 40 and bill.batch == "FAILED" and not bill.successful
    for bad in (report,pair(r,batch="FAILED"),pair(r,code="1:0")):
        with pytest.raises(Refused):
            accounting.completed(bad,r.j.identity())
    with pytest.raises(Refused):
        accounting.earlier(report,r.j.identity(),replace(r.j,restart=1))

def pending_sync(tmp_path):
    r = Rig(tmp_path)
    r.bind()
    r.until(190)
    r.j = replace(r.j, phase="CONFIGURING",start=r.t,end=r.t+1080)
    r.g.tick()
    r.j = replace(r.j, phase="RUNNING")
    return r, watch.Watch(r.w,r.j,r.store,r.now)


@pytest.mark.parametrize("lag", [0,2,3.75])
def test_sync_first_running_once(tmp_path, lag):
    r, host = pending_sync(tmp_path)
    if lag == 0:
        r.g.tick()
    def wait(delay):
        assert not (r.store.root/"batch").exists()
        r.t += delay
        if r.t >= T+190+lag:
            r.g.tick()
    host.claim(wait)
    assert r.t == T+190+lag
    assert r.store.read("batch")["seq"] == r.store.read("lease")["seq"]
    with pytest.raises(FileExistsError):
        watch.Watch(r.w,r.j,r.store,r.now).claim()
    assert not (r.store.root/"revoked").exists()


@pytest.mark.parametrize("mode", ["timeout","late","expired","wrong-id","restart","storage","revoked",
                                  "exhausted","stale","deadline"])
def test_sync_never_starts_child_on_fault(tmp_path, mode):
    r, host = pending_sync(tmp_path)
    child = Mock()
    def wait(delay):
        r.t += delay
        if mode == "timeout":
            return
        if mode == "revoked":
            r.g.abort()
        elif mode == "storage":
            (r.store.root/"lease").write_text("broken")
        elif mode == "late":
            r.t += watch.SYNC
            r.g.tick()
        else:
            changes = {"expired":dict(expires=0), "wrong-id":dict(jid="102"), "restart":dict(restart=1),
                       "exhausted":dict(charge=900), "stale":dict(issued=T+180,expires=T+188),
                       "deadline":dict(deadline=T+1600)}
            r.store.put("lease",{**r.store.read("lease"),**changes[mode]},True)
    with pytest.raises((ValueError,OSError)):
        host.supervise(child,wait)
    child.start.assert_not_called()
    assert (r.store.root/"admission").exists() and not (r.store.root/"batch").exists()
    assert (r.store.root/"revoked").exists()
    with pytest.raises(Refused):
        watch.Watch(r.w,r.j,r.store,r.now).claim()


def test_receipt_identity_loss_does_not_cancel_foreign(tmp_path):
    r = Rig(tmp_path)
    req = collector.Read(("scontrol","show","job","-o","101"))
    source = collector.Collector(r.w,r.store,ROOT,collector.Tape([
        (req,control(replace(r.j,submit=T+6)),0.01)]))
    source.attach(r.j,T+5,T+10)
    with pytest.raises(Refused):
        source.cancel_if_same(r.j.identity())
    assert not source.cancelled


def test_real_group_stop_via_local_posix(monkeypatch):
    """A private Perl POSIX session leader and a child, both ignoring TERM."""
    perl = shutil.which("perl") if os.name == "posix" else "C:/Program Files/Git/usr/bin/perl.exe"
    if not perl or not Path(perl).exists():
        pytest.skip("No local POSIX Perl")
    proc = subprocess.Popen([perl, str(ROOT/"tests/if8_group.pl")], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE)
    def message():
        return guard.bounded(proc.stdout.readline, timeout=7).decode().strip()
    def request(op):
        proc.stdin.write(op.encode()+b"\n")
        proc.stdin.flush()
        return message()
    try:
        ready = message().split()
        assert ready[0] == "READY"
        pid, worker, pgid, parent = map(int,ready[1:])
        assert pid == pgid and pid != parent and worker not in (parent,pid)
        sent = []
        def send(current, sig):
            assert current == pid
            op = {15:"TERM",9:"KILL"}[sig]
            assert int(request(op).split()[1]) > 0
            sent.append(op)
        def wait(timeout):
            ack = request(f"WAIT {timeout}")
            if ack == "LIVE":
                raise subprocess.TimeoutExpired("private leader",timeout)
            assert ack == "REAPED"
        # Forward signal operations to the local POSIX API. No PID crosses the IPC boundary.
        monkeypatch.setattr(watch,"os",SimpleNamespace(getpgid=lambda _:pgid,getpgrp=lambda:parent,
                                                     killpg=send))
        monkeypatch.setattr(watch,"signal",SimpleNamespace(SIGTERM=15,SIGKILL=9))
        group = watch.Group(SimpleNamespace(pid=pid,wait=wait))
        started = time.monotonic()
        guard.bounded(group.stop,timeout=policy.STOP_TIMEOUT)
        assert policy.TERM_GRACE-.05 <= time.monotonic()-started < policy.STOP_TIMEOUT
        assert sent == ["TERM","KILL"] and proc.wait(timeout=1)==0
    finally:
        proc.stdin.close()
        proc.wait(timeout=8)
        proc.stdout.close()

def test_archive_preserves_v2():
    pin = json.loads((ROOT/"docs/g0/if8-window-v2-manifest.json").read_bytes())
    data, report = package.assemble(package.V2_REPORT)
    assert pin == report and report["guard"] == package.V2
    assert package.sha(data) == "f096861dd01874c3eae4b961dd10cac095193af2fa163bd295ddb941230bee17"


@pytest.mark.parametrize("raw", ["0","36865","-1","12.5","1\n2","3 MiB","nan",""])
def test_invalid_device_response(raw):
    with pytest.raises(Refused):
        runtime.mib(runtime.Frame(raw))


def test_timeout_limits():
    assert runtime.mib(runtime.Frame("36864\n", 2.99)) == 36864
    for elapsed in (3,3.1,5.1):
        with pytest.raises(Refused):
            runtime.mib(runtime.Frame("1",elapsed))
    assert runtime.DEVICE_TIMEOUT*10**9 < telemetry.GAP_NS


def test_external_only_on_synthetic_assets(tmp_path):
    code = tmp_path/"code"
    (code/"cascade").mkdir(parents=True)
    (code/"hpc").mkdir()
    data = tmp_path/"data"
    data.mkdir()
    train = data/"if_train.jsonl"
    train.write_bytes(b"fixture")
    (code/"hpc/data.sha256").write_text(package.sha(train.read_bytes())+"  data/if_train.jsonl\n")
    rev = "a"*40
    model = tmp_path/".cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots"/rev
    model.mkdir(parents=True)
    members = {}
    for name in ("config.json","tokenizer.json","model.safetensors.index.json","fake.safetensors"):
        (model/name).write_bytes(name.encode())
        members[name] = package.sha(name.encode())
    (code/"cascade/qwen3.json").write_text(json.dumps(dict(repo="Qwen/Qwen3-1.7B",revision=rev,sha256=members)))
    image, overlay = tmp_path/"test.sif", tmp_path/"test.ext3"
    image.write_bytes(b"image")
    overlay.write_bytes(b"overlay")
    trust = {"sif":package.sha(b"image"),"overlay":package.sha(b"overlay")}
    files = {p.relative_to(code).as_posix():package.sha(p.read_bytes()) for p in code.rglob("*") if p.is_file()}
    manifest = json.dumps({"files":files}).encode()
    (code/"MANIFEST.json").write_bytes(manifest)
    report = dict(files=files,manifest_sha256=package.sha(manifest))
    args = code,report,tmp_path,image,overlay,trust
    assert artifacts.inspect(*args)["model"] == members
    for path in (image,overlay,train,model/"tokenizer.json",model/"fake.safetensors",code/"hpc/data.sha256"):
        raw = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError):
            artifacts.inspect(*args)
        path.write_bytes(raw)
    (model/"extra.safetensors").touch()
    with pytest.raises(Refused):
        artifacts.inspect(*args)


def test_recorded_driver_argv(archive,tmp_path,monkeypatch):
    code, out = tmp_path/"code", tmp_path/"out"
    report = unpack(archive,code)
    r = Rig(tmp_path, report["tar_sha256"])
    r.bind()
    host = r.running()
    host.claim()
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    io = runtime.FixtureIO([runtime.Frame("30000")]*7+[runtime.Frame("31001")])
    backend = LocalPayload(code,out)
    result = runtime.inside(host,backend,io,code,report,out)
    assert io.calls == [runtime.CONTAINER,runtime.PROBE,tuple(backend.batch.command(out,"pinned"))]+[runtime.DEVICE]*8
    assert result["device"]["peak_mib"] == 31001
    for i, stage in enumerate(watch.STAGES):
        message = r.store.read(f"progress-{i}")
        assert (message["pid"],message["key"],message["stage"]) == (os.getpid(),host.key,stage)
    watch.verify_outputs(out,result,"101")


def test_revocation_inside_measurement(archive,tmp_path):
    code, out = tmp_path/"code", tmp_path/"out"
    report = unpack(archive,code)
    r = Rig(tmp_path, report["tar_sha256"])
    r.bind()
    host = r.running()
    host.claim()
    io = runtime.FixtureIO([])
    def revoke():
        r.g.abort()
        return runtime.Frame("33000")
    io.device = revoke
    with pytest.raises(Refused, match="Revoked"):
        runtime.inside(host,LocalPayload(code,out),io,code,report,out)
    assert io.stopped and not (out/"draft.json").exists()


def test_legacy_queue_examples():
    # Historical displays show coexistence. They lack SubmitTime and owner,
    # so the UI rows alone can never satisfy the new preflight.
    for path,portal,cpu in [("if8-status.txt","75804","75819"),("74989-state.txt","74977","74986")]:
        text = (ROOT/"docs/g0"/path).read_text()
        assert portal+" n2c48m24 ood-jupyter R" in text and cpu+" n2c48m24 E0-guard R" in text
        with pytest.raises(Refused):
            policy.preconditions(replace(E, queue=(portal,cpu)), "alice",cpu,T)

def test_history_separate_step_tables():
    snapshot = (ROOT / "docs/g0/window-account.txt").read_text()
    result = accounting.historical_pairs(Response(snapshot,"UTC"))
    assert len(result) == 9
    assert [jid for (jid, db), ok in result.items() if ok] == ["74986"]
    assert len([jid for jid, db in result if jid=="74389"]) == 2
    with pytest.raises(Refused):
        accounting.historical_pairs(Response(snapshot.replace("05:51:02","05:51:05"),"UTC"))


def test_requeued_parent_needs_all_older_steps(tmp_path):
    r = Rig(tmp_path)
    current = replace(r.j, restart=1, submit=T+236, original=T+5)
    capture = pair(r, "REQUEUED", "CANCELLED")
    with pytest.raises(Refused):
        accounting.earlier(capture, r.j.identity(), current)
    orphan = replace(capture,text=capture.text.replace("batch|333","batch|334"))
    with pytest.raises(Refused):
        accounting.earlier(orphan,r.j.identity(),current)
    only_parent = Response(capture.text.splitlines()[0],"UTC")
    assert accounting.earlier(only_parent,r.j.identity(),current) == [guard.Attempt(0,"333",40)]


def test_collection_cannot_downgrade_to_id_only(tmp_path):
    r = Rig(tmp_path)
    r.g.scheduler = collector.Collector(r.w,r.store,ROOT,collector.Tape([]),PAIR)
    with pytest.raises(Refused,match="collector snapshot"):
        r.g.prepare(r.cpu,E)
    assert not r.store.root.exists()


def test_acknowledging_terminal_requires_step_evidence(tmp_path):
    r = Rig(tmp_path)
    end = replace(r.j, start=T+190,end=T+230,phase="COMPLETED")
    prefix = [(collector.Read(("scontrol","show","job","-o",j.jid)),control(j),0.02)
              for j in (CPU_JOB,end)]
    read = collector.Read(("sacct","-D","-nP","-u","alice","-A",ACCOUNT,"-S",collector.BASE,
                           "-j","101","-o",accounting.COLUMNS))
    r.store.reserve()
    for reply in [pair(r,batch="FAILED"),pair(r)]:
        source = collector.Collector(r.w,r.store,ROOT,collector.Tape(prefix+[(read,reply,0.01)]))
        source.attach(r.j,T+5,T+10)
        if "FAILED" in reply.text:
            with pytest.raises(Refused):
                source.snapshot(r.j.identity())
        else:
            assert source.snapshot(r.j.identity())[1].phase=="COMPLETED"
