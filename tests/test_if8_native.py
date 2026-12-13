"""Actual adapter code, isolated Python leaves, synthetic files and historical text only."""
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hpc.if8_window import bridge, guard, inventory, native, package, policy, replay, worker
from hpc.if8_window import watch, runtime
from hpc.if8_window.policy import Refused
from test_if8_evidence import control
from test_if8_interfaces import Q, QUEUE, PAIR, PORTAL, pending_sync, pair
from test_if8_window import CPU_JOB, ROOT, Rig, T, LocalPayload, archive, unpack


@pytest.mark.parametrize("nodes", ["1-1", "1", "1-2", "0", "01", "1,1", "two", "1-", ""])
def test_one_node_exact(tmp_path, nodes):
    j = Rig(tmp_path).j
    row = control(j)
    row = replace(row, text=row.text.replace("NumNodes=1", "NumNodes="+nodes))
    if nodes in ("1-1", "1"):
        assert replay.job(row) == j
    else:
        with pytest.raises(Refused):
            replay.job(row)


@pytest.mark.parametrize("delta", [0, 1, 2, 2.001])
def test_controller_ahead_without_extended_cutoffs(tmp_path, delta):
    rig = Rig(tmp_path)
    if delta <= 2:
        rig.w.ready(rig.cpu, T-delta, initial=True)
        policy.queue_proof(Q, "alice", "100", T-delta)
    else:
        with pytest.raises(Refused):
            rig.w.ready(rig.cpu, T-delta, initial=True)
        with pytest.raises(Refused):
            policy.queue_proof(Q, "alice", "100", T-delta)
    with pytest.raises(Refused):
        rig.w.ready(rig.cpu, T+60.01, initial=True)
    with pytest.raises(Refused):
        rig.w.binding(rig.j, T+5, T+65.01)


def test_sync_first_pulse_latched_but_recheck_required(tmp_path):
    r, host = pending_sync(tmp_path)
    read = host.inspect

    def wait(delay):
        r.t += delay
        if r.t >= T+194:
            r.g.tick()

    def delayed(**kw):
        if not kw.get("syncing"):
            r.t += .25  # second read across the 4 s edge
        return read(**kw)

    host.inspect = delayed
    host.claim(wait)
    assert r.t == T+194.5 and r.store.read("batch")["at"] == T+194
    r.g.tick()
    assert r.g.entered == 0


@pytest.mark.parametrize("fault", ["revoked", "late", "entry"])
def test_sync_last_read_is_not_a_renewal(tmp_path, fault):
    if fault == "entry":
        r = Rig(tmp_path)
        r.bind()
        host = r.running(270)
        r.until(403.25)
    else:
        r, host = pending_sync(tmp_path)
    read = host.inspect

    def wait(delay):
        r.t += 4.01 if fault == "late" else delay
        r.g.tick()

    def delayed(**kw):
        if not kw.get("syncing"):
            if fault == "revoked":
                r.store.revoke()
            elif fault == "entry":
                r.t += .8
        return read(**kw)
    host.inspect = delayed
    with pytest.raises(Refused):
        host.claim(wait)
    assert not (r.store.root/"batch").exists()


def test_utc_scoped_controller_reads(tmp_path, monkeypatch):
    r = Rig(tmp_path)
    c = native.NativeCollector(r.w, r.store, ROOT, PAIR)
    s = policy.stamp
    nodes = ["b-19-10", "b-19-20"]
    flags = []
    def response(args, timeout):
        flags.append(args[0])
        assert timeout == .8
        if args == native.QUEUE:
            return "\n".join(f"{n}|{s(T-10)}|RUNNING|{policy.GPU}" for n in nodes), .02
        if args == native.NODES:
            return "\n".join(f"NodeName={n} Gres=gpu:a100:1 State=ALLOCATED+CLOUD "
                             f"BootTime={s(T-60)} SlurmdStartTime={s(T-14)}" for n in nodes), .02
        if args[0] == "squeue":
            return QUEUE, .02
        if args[0] == "sshare":
            return f"{policy.ACCOUNT}|alice|gres/gpu=18000|gres/gpu=865|gres/gpu=23", .02
        if args[0] == "scontrol":
            return control({"99":PORTAL,"100":CPU_JOB,"101":r.j}[args[-1]]).text, .02
        if "-X" in args:
            return "74986|COMPLETED\n75819|CANCELLED by 0", .02
        return (ROOT/"docs/g0/window-gpu.psv").read_text(), .02
    monkeypatch.setattr(native, "capture", response)
    evidence = c.evidence(replace(Q, nodes=()))
    assert len(evidence.nodes) == 2
    assert policy.preconditions(evidence, "alice", "100", T) == 17112*60-1800
    assert policy.ledger(*c.prior_records()) == (7523, 6376)
    for args in [("scontrol","show","job","-o","999"), ("sbatch",), ("sshare","--all")]:
        with pytest.raises(Refused):
            c.read(*args)
    receipt = replay.Response("101;burst\n", "UTC")
    assert c.observe_receipt(receipt, "burst", T+5, T+9) == r.j
    with pytest.raises(Refused):
        c.observe_receipt(receipt, "burst", T+5, T+9)
    with pytest.raises(Refused, match="DENIED"):
        c.cancel_if_same(c.binding)
    assert set(flags) == {"squeue","scontrol","sshare","sacct"}


def test_parallel_controller_and_claim_reads_requeue(tmp_path, monkeypatch):
    r = Rig(tmp_path)
    r.store.reserve()
    c = native.NativeCollector(r.w, r.store, ROOT)
    c.attach(r.j,T+5,T+10)
    active = replace(r.j, restart=1, submit=T+236, original=T+5, eligible=T+237)
    first = pair(r, "REQUEUED").text.splitlines()[0]
    ready = threading.Barrier(4, timeout=.6)
    claim = c.read_claim
    def read_claim():
        ready.wait()
        return claim()
    monkeypatch.setattr(c, "read_claim", read_claim)
    def response(args, timeout):
        ready.wait()
        if args[0] == "sacct":
            return first, .1
        return control(CPU_JOB if args[-1] == "100" else active).text, .1
    monkeypatch.setattr(native, "capture", response)
    assert c.snapshot(c.binding) == (r.cpu, active, [guard.Attempt(0,"333",40)], None)


def test_no_late_response_or_out_of_order_submission(tmp_path,monkeypatch):
    r = Rig(tmp_path)
    j = replace(r.j, submit=T-1, eligible=T+179)
    with pytest.raises(Refused):
        r.w.binding(j, T, T+1)
    monkeypatch.setattr(native,"TIMEOUT",.05)
    with pytest.raises(TimeoutError):
        native._parallel(lambda: time.sleep(.12), lambda: True)


def leaf(code, **options):
    exe = sys._base_executable if os.name == "nt" else sys.executable
    return subprocess.Popen([exe, "-I", "-B", "-c", code],
                            stdin=subprocess.DEVNULL, **options)


@pytest.mark.parametrize("mode", ["ok", "bad", "ambiguous", "timeout"])
def test_bounded_transport_local_only(monkeypatch, mode):
    children = []
    def spawn(args, **options):
        assert args == ("local-leaf",) and options["env"]["TZ"] == "UTC"
        children.append(leaf(dict(ok="print(123)", bad="raise SystemExit(1)",
                                  ambiguous="import sys;print('!',file=sys.stderr)",
                                  timeout="import time;time.sleep(10)")[mode], **options))
        return children[-1]
    monkeypatch.setattr(native, "_spawn", spawn)
    if mode == "ok":
        assert native.capture(("local-leaf",), .8)[0].strip() == "123"
    else:
        with pytest.raises(TimeoutError if mode == "timeout" else Refused):
            native.capture(("local-leaf",), .4)
    assert children[0].poll() is not None


@pytest.mark.parametrize("bad", ["uid","pid","pgid","session","birth","new-writer","digest","none"])
def test_namespace_binding_even_if_launcher_pid_differs(tmp_path, monkeypatch, bad):
    r = Rig(tmp_path)
    r.store.reserve()
    host = watch.Watch(r.w, r.j, r.store, r.now)
    child = bridge.Container(host, None, {})
    child.group = SimpleNamespace(pgid=71, leader=SimpleNamespace(pid=71))
    proc = tmp_path/"92"
    proc.mkdir()
    (proc/"status").write_text("NSpid:\t92\t7\n")
    line = "92 (python (worker)) " + " ".join(["x"]*19+["47317"])
    (proc/"stat").write_text(line)
    monkeypatch.setattr(bridge,"Path",lambda p: tmp_path)
    monkeypatch.setattr(bridge,"os",SimpleNamespace(
        getuid=lambda:10, getgid=lambda:1, getpgrp=lambda:2,
        getpgid=lambda _:72 if bad=="pgid" else 71, getsid=lambda _:72 if bad=="session" else 71))
    monkeypatch.setattr(bridge, "socket", SimpleNamespace(
        SOL_SOCKET=1, SCM_CREDENTIALS=2, CMSG_SPACE=lambda size: size+8))
    uid = 11 if bad=="uid" else 10
    ancillary = [(1, 2, bridge.UCRED.pack(92,uid,1))]
    row = dict(seq=0, key=host.key, stage="container", pid=8 if bad=="pid" else 7, result=None)
    actual = guard.digest(row).encode()
    child.channel = Mock()
    child.channel.recvmsg.return_value = (b"bad" if bad=="digest" else actual, ancillary, 0, None)
    child.channel.send.return_value = 64
    if bad == "birth":
        original = Path.read_text
        ticks = iter([line, line.replace("47317","47318")])
        monkeypatch.setattr(Path, "read_text", lambda p: next(ticks) if p.name=="stat" else original(p))
    if bad == "new-writer":
        child.bound_peer = (92,47316,7,10,1,71)
    if bad != "none":
        with pytest.raises(Refused):
            child.authenticate(row)
        child.channel.send.assert_not_called()
    else:
        child.authenticate(row)
        assert child.bound_peer == (92,47317,7,10,1,71)
        child.channel.send.assert_called_once_with(actual)
        assert r.store.read("peer-0")["digest"] == actual.decode()


def test_missing_credential_or_dropped_ack(tmp_path):
    with pytest.raises(Refused):
        bridge.sender([], 0)
    with pytest.raises(Refused):
        bridge.sender([("","","")], 1)
    r = Rig(tmp_path)
    r.store.reserve()
    channel = Mock()
    channel.send.return_value = 64
    channel.recv.return_value = b""
    with pytest.raises(Refused):
        bridge.BoundPublisher(r.store, "a"*64, channel).publish("container")
    channel.set_inheritable.assert_called_once_with(False)
    assert not (r.store.root / "pending").exists()


def test_terminal_requires_entire_bound_journal(tmp_path):
    r = Rig(tmp_path)
    r.store.reserve()
    for i, stage in enumerate(watch.STAGES):
        row = dict(seq=i, key="key", stage=stage, result={"hashes":{}} if i==5 else None, pid=7)
        r.store.put(f"progress-{i}", row)
        r.store.put(f"peer-{i}", dict(key="key",digest=guard.digest(row),process=[92,44,7,10,1,71]))
    result = dict(hashes={},peer_chain=guard.digest([r.store.record(f"peer-{i}") for i in range(6)]))
    bridge.verify_chain(r.store,"key",result)
    with pytest.raises(Refused):
        bridge.verify_chain(r.store,"key",{"hashes":{}})
    with pytest.raises(Refused):
        bridge.verify_chain(r.store,"key",dict(result,hashes={"foreign":1}))
    (r.store.root/"peer-2").unlink()
    with pytest.raises(FileNotFoundError):
        bridge.verify_chain(r.store,"key",result)


def test_private_channel_anchors_transcript_in_candidate(tmp_path,monkeypatch):
    r = Rig(tmp_path)
    r.store.reserve()
    host = watch.Watch(r.w,r.j,r.store,r.now)
    child = bridge.Container(host,None,{})
    child.group = SimpleNamespace(pgid=17)
    child.channel = Mock()
    child.channel.send.return_value = 64
    monkeypatch.setattr(bridge,"select",SimpleNamespace(select=lambda *a: ([True],[],[])))
    monkeypatch.setattr(bridge,"socket",SimpleNamespace(CMSG_SPACE=lambda _:72))
    monkeypatch.setattr(bridge,"sender",lambda *_:(20,10,1))
    monkeypatch.setattr(bridge,"process_identity",lambda *_:(20,4355,7,10,1,17))
    for i,stage in enumerate(watch.STAGES):
        row = dict(seq=i,key=host.key,stage=stage,pid=7,result={"hashes":{}} if i==5 else None)
        r.store.put(f"progress-{i}",row)
        child.channel.recvmsg.return_value = (guard.digest(row).encode(),[],0,None)
        [(phase,result)] = child.progress()
        assert phase == stage
    assert result["peer_chain"] == guard.digest(child.receipts)
    bridge.verify_chain(r.store,host.key,result)
    for i in range(6):
        row = r.store.read(f"peer-{i}")
        row["process"][1] += 1
        r.store.put(f"peer-{i}",row,True)
    with pytest.raises(Refused):
        bridge.verify_chain(r.store,host.key,result)


def portal_records(j=PORTAL):
    row = replay.Response(QUEUE.splitlines()[0], "UTC")
    job = control(j)
    return ("alice", *PAIR), T-4, row, replace(job, text=job.text + " AllocTRES=cpu=2")


def portal_env():
    return dict(SLURM_JOB_ID="99", SLURM_JOB_USER="alice", SLURM_JOB_ACCOUNT=policy.ACCOUNT,
                SLURM_JOB_PARTITION=policy.CPU, SLURM_JOB_NAME="ood-jupyter")


@pytest.mark.parametrize("fault", ["unregistered","no-env","second","stale","foreign","wrong-submit",
                                    "guard","gpu","requeue","pending","wrong-env","lost",
                                    "missing-alloc","allocated-gpu"])
def test_portal_verification_before_io(monkeypatch, fault):
    changes = {"foreign":dict(user="other"), "wrong-submit":dict(submit=T-96),
               "guard":dict(name="IF8w-guard"), "gpu":dict(gpus=1), "requeue":dict(restart=1),
               "pending":dict(phase="PENDING")}
    reg, when, queue, job = portal_records(replace(PORTAL, **changes.get(fault,{})))
    env = {} if fault=="no-env" else portal_env()
    if fault=="second":
        queue = replay.Response(QUEUE,"UTC")
    if fault=="stale":
        when = T-40
    if fault=="wrong-env":
        env["SLURM_JOB_ID"] = "100"
    if fault=="missing-alloc":
        job = control(PORTAL)
    if fault=="allocated-gpu":
        job = replace(job, text=job.text + ",gres/gpu=1")
    if fault!="unregistered":
        read = Mock(return_value=(reg,when,queue,job))
        if fault=="lost":
            read.side_effect = TimeoutError
        monkeypatch.setattr(inventory,"_portal_records",read)
    monkeypatch.setattr(inventory,"time",SimpleNamespace(time=lambda:T-3))
    monkeypatch.setattr(inventory,"os",SimpleNamespace(environ=env))
    layout = Mock()
    with pytest.raises((Refused,TimeoutError)):
        inventory.before_window(layout, {}, {})
    layout.metadata.assert_not_called()


def test_pre_window_only(tmp_path, monkeypatch):
    code, scratch = tmp_path/"code", tmp_path/"scratch"
    (code/"cascade").mkdir(parents=True)
    (code/"hpc").mkdir()
    (scratch/"data").mkdir(parents=True)
    (scratch/"data/if_train.jsonl").write_bytes(b"IF")
    (code/"hpc/data.sha256").write_text(package.sha(b"IF")+"  data/if_train.jsonl\n")
    layout = inventory.Layout(code,scratch,tmp_path/"image",tmp_path/"overlay")
    layout.image.write_bytes(b"image")
    layout.overlay.write_bytes(b"overlay")
    names = ["config.json","tokenizer.json","model.safetensors.index.json","weights.safetensors"]
    pins = {k:package.sha(k.encode()) for k in names}
    (code/"cascade/qwen3.json").write_text(json.dumps(
        dict(repo="Qwen/Qwen3-1.7B",revision="a"*40,sha256=pins)))
    model = layout.model()
    model.mkdir(parents=True)
    for k in names:
        (model/k).write_bytes(k.encode())
    report = dict(tar_sha256="b"*64, files={p.relative_to(code).as_posix():package.sha(p.read_bytes())
                                            for p in code.rglob("*") if p.is_file()})
    manifest = json.dumps(report).encode()
    (code/"MANIFEST.json").write_bytes(manifest)
    report["manifest_sha256"] = package.sha(manifest)
    args = layout,report,{"sif":package.sha(b"image"),"overlay":package.sha(b"overlay")}
    monkeypatch.setattr(inventory,"time",SimpleNamespace(time=lambda:T-3))
    portal = Mock(return_value=portal_records())
    monkeypatch.setattr(inventory, "_portal_records", portal)
    env = portal_env()
    fs = SimpleNamespace(environ=env,ST_RDONLY=1,statvfs=Mock(return_value=SimpleNamespace(f_flag=1)))
    monkeypatch.setattr(inventory,"os",fs)
    inv = inventory.before_window(*args)
    assert portal.call_count == 2 and inv.pins["model"] == pins
    w = Rig(tmp_path, "b"*64).w
    env["SLURM_JOB_ID"] = "100"
    monkeypatch.setattr(inventory.artifacts,"file_digest",Mock(side_effect=AssertionError))
    with pytest.raises(Refused):
        inventory.before_window(*args)
    inv.check_host(w)
    with pytest.raises(Refused):
        replace(inv, finished=T-2).check_host(w)
    with pytest.raises(Refused):
        inv.check_host(replace(w,package_sha="c"*64))
    assert f"{layout.overlay}:ro" in layout.argv(5)
    assert layout.environment()["VLLM_USE_V1"] == "0"
    (model/names[-1]).write_bytes(b"drift")
    with pytest.raises(Refused):
        inv.check_host(w)
    inventory.artifacts.file_digest.assert_not_called()
    # No host images or device/inode comparisons in the inner view.
    for name in ("cascade", "hpc"):
        (scratch/name).mkdir()
    monkeypatch.chdir(scratch)
    layout.image.unlink()
    layout.overlay.unlink()
    monkeypatch.setattr(inventory.Layout,"metadata",Mock(side_effect=AssertionError))
    inv.check_container(w)
    assert {c.args[0] for c in fs.statvfs.call_args_list} == {
        code,scratch/"hpc",scratch/"cascade",scratch/"data",scratch/".cache/huggingface/hub",model}
    fs.statvfs.return_value = SimpleNamespace(f_flag=0)
    with pytest.raises(Refused):
        inv.check_container(w)


def test_reserved_device_cleanup_and_limited_nodes(monkeypatch):
    capture = Mock(return_value=("31000", 0.1))
    monkeypatch.setattr(native, "capture", capture)
    assert worker._sample() == 31000
    capture.assert_called_once_with(runtime.DEVICE, 2.4)
    assert native.NODES == ("scontrol", "show", "nodes", "b-19-[1-400]", "-o")


def test_local_no_step_interval_and_exit(monkeypatch,tmp_path):
    r = Rig(tmp_path)
    r.bind()
    host = r.running()
    host.claim()
    args = ["torchrun","--standalone","--nproc_per_node=1","-m","cascade.train"]
    driver = worker.Worker(host,SimpleNamespace(command=lambda *_:args),None)
    driver.trace = SimpleNamespace(out=tmp_path)
    monkeypatch.setattr(native, "_spawn", lambda _:leaf("import time;time.sleep(2.3)"))
    monkeypatch.setattr(worker,"_sample",lambda:30500)
    readings = list(driver.training(args))
    assert len(readings)>=4 and all(event.used_mib==30500 for event in readings)
    assert 1.65 < (readings[2].monotonic_ns-readings[0].monotonic_ns)/1e9 < 2.3
    with pytest.raises(Refused):
        list(driver.training(args))


@pytest.mark.parametrize("failure", ["revoked", "slow", "probe", "over", "exit"])
def test_local_cleanup(monkeypatch,tmp_path,failure):
    r = Rig(tmp_path)
    r.bind()
    host = r.running()
    host.claim()
    args = ["torchrun","--standalone","--nproc_per_node=1","-m","cascade.train"]
    driver = worker.Worker(host,SimpleNamespace(command=lambda *_:args),None)
    driver.trace = SimpleNamespace(out=tmp_path)
    def read():
        if failure=="slow":
            time.sleep(3.1)
        if failure=="over":
            return runtime.mib(runtime.Frame("36865"))
        if failure=="revoked":
            r.store.revoke()
        return 30999
    proc = leaf("raise SystemExit(2)" if failure=="exit" else "import time;time.sleep(12)")
    monkeypatch.setattr(native,"_spawn",lambda _:proc)
    monkeypatch.setattr(worker,"_sample",read)
    if failure=="probe":
        r.store.revoke()
        # First synchronous gate must pass, then loss must stop the probe.
        driver.gate = Mock(side_effect=[None,Refused("lost")])
    try:
        with pytest.raises((Refused,TimeoutError)):
            driver.probe() if failure=="probe" else list(driver.training(args))
        assert proc.poll() is not None and not (r.store.root/"pending").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)


def test_full_worker_uses_one_trace_per_observation(archive,tmp_path,monkeypatch):
    code, out, source = tmp_path/"code", tmp_path/"out", tmp_path/"source"
    report = unpack(archive, code)
    r = Rig(tmp_path,report["tar_sha256"])
    r.bind()
    host = r.running()
    host.claim()
    source.mkdir()
    producer = LocalPayload(code,source)
    cmd = producer.batch.command(out,"pinned")
    assert len(list(producer.training(cmd))) == 8
    monkeypatch.setenv("SLURM_JOB_ID","101")
    monkeypatch.setenv("VLLM_USE_V1","0")
    publisher = Mock()
    driver = worker.Worker(host,producer.batch,publisher)
    calls = []
    original = producer.batch.Trace.update
    def update(trace,final=False):
        calls.append(final)
        return original(trace,final)
    monkeypatch.setattr(producer.batch.Trace,"update",update)
    children = []
    # One harmless writer publishes the 8 synthetic fixture updates on its
    # own clock. The supervisor receives no completion notifications.
    script = """
from pathlib import Path
import time,shutil
root = Path.cwd()
src, dest = root/'source', root/'out'
shutil.copytree(src/'checkpoint-8',dest/'checkpoint-8')
shutil.copyfile(src/'run.json',dest/'run.json')
time.sleep(.35)
for i in range(8):
    for name,count in [('reward_samples.jsonl',64),('metrics.jsonl',1)]:
        rows = (src/name).read_bytes().splitlines(True)
        with (dest/name).open('ab') as f:
            f.writelines(rows[count*i:count*(i+1)])
    time.sleep(1.25)
"""
    def spawn(args, **kw):
        assert args in (runtime.PROBE, tuple(cmd),runtime.DEVICE)
        assert not kw.get("start_new_session")
        leaf_code = script if args == tuple(cmd) else ("print(31000)" if args==runtime.DEVICE else "pass")
        proc = leaf(leaf_code,cwd=tmp_path,**kw)
        children.append(proc)
        return proc
    monkeypatch.setattr(native,"_spawn",spawn)
    result = driver.finish(code,report,out)
    assert result["device"]["count"]>8
    assert calls == [False]*result["device"]["count"] + [True]
    assert [c.args[0] for c in publisher.publish.call_args_list] == list(watch.STAGES)
    assert not (out/"staged-draft.json").exists() and not (out/"if8.json").exists()
    assert all(p.poll()==0 for p in children)
    watch.verify_outputs(out,result,"101")


@pytest.mark.parametrize("failure", ["lost-before", "lost-after", "identity", "storage"])
def test_no_draft_on_publication_fault(archive,tmp_path,monkeypatch,failure):
    from hpc.if8_window import payload
    code, out = tmp_path/"code", tmp_path/"out"
    report = unpack(archive,code)
    r = Rig(tmp_path,report["tar_sha256"])
    r.bind()
    host = r.running()
    host.claim()
    backend = LocalPayload(code,out)
    seal, link = backend.batch.seal, os.link
    monkeypatch.setenv("SLURM_JOB_ID","999" if failure=="identity" else "101")
    def disrupted(*args):
        seal(*args)
        if failure=="lost-before":
            r.store.revoke()
    def publish(src,dst):
        if failure=="storage":
            raise OSError("unavailable")
        link(src,dst)
        if failure=="lost-after":
            r.store.revoke()
    backend.batch.seal = disrupted
    monkeypatch.setattr(payload,"os",SimpleNamespace(link=publish))
    with pytest.raises((Refused,OSError)):
        payload.exercise(backend,host,code,report,out)
    assert not (out/"draft.json").exists() and not (r.store.root/"pending").exists()
    assert (out/"staged-draft.json").exists()


def test_denied_without_runtime_switches(tmp_path,monkeypatch):
    monkeypatch.setattr(native.subprocess,"Popen",Mock(side_effect=AssertionError("no process")))
    r = Rig(tmp_path)
    c = native.NativeCollector(r.w,r.store,ROOT)
    with pytest.raises(Refused):
        guard.Guard(r.w,r.store,c,r.now).prepare(r.cpu,Q)
    for call in [lambda:c.control("100"), lambda:worker._outside(None,None),
                 lambda:worker._inside(-1), inventory.site_inputs, worker._sample]:
        with pytest.raises(Refused,match="DENIED"):
            call()
    native.subprocess.Popen.assert_not_called()


@pytest.mark.parametrize("module", ["", ".collector", ".runtime", ".artifacts", ".payload",
                                    ".native", ".inventory", ".bridge", ".worker"])
def test_module_always_closed(module):
    proc = subprocess.run([sys.executable,"-B","-m","hpc.if8_window"+module,"--live"],
                          cwd=ROOT, capture_output=True, timeout=5)
    assert proc.returncode!=0 and b"DENIED" in proc.stderr


def test_preserve_v3_and_frozen_source(archive,tmp_path):
    old = json.loads((ROOT/"docs/g0/if8-window-v3-manifest.json").read_bytes())
    data, report = package.assemble(package.V3_REPORT)
    assert old == report
    assert package.sha(data)=="dfb92ddc80d284402c5e4fbe1d45e2d49fdc1cd402f70b6e3f5d70056f8214c6"
    current = unpack(archive,tmp_path)
    assert current["schema"]=="native-source" and current["scope"]=="offline-only"
    for name in package.FILES:
        assert current["files"][name]==old["files"][name]
    src = (tmp_path/"hpc/if8_batch.py").read_bytes()
    assert b"file_sha256(DATA) == DATA_SHA" in src
    assert b"require_pinned_source(model, model_fingerprint(model))" in src
    assert (tmp_path/"cascade/provenance.py").read_bytes() == package.git(
        "cat-file","blob",package.FROZEN+":cascade/provenance.py")


def test_fingerprint_in_fresh_process(archive,tmp_path):
    unpack(archive,tmp_path/"code")
    script = """
from pathlib import Path
import hashlib, runpy
fn = runpy.run_path("code/cascade/provenance.py")["model_fingerprint"]
assert fn(None) is None
p = Path("artificial")
p.mkdir()
(p/"config.json").write_bytes(b"{}")
for value in (b"aaa", b"bbb"):
    (p/"test.safetensors").write_bytes(value)
    assert fn(p)["test.safetensors"] == hashlib.sha256(value).hexdigest()
"""
    proc = leaf(script,cwd=tmp_path)
    assert proc.wait(timeout=5) == 0


def test_preserve_native_source():
    old = json.loads((ROOT/"docs/g0/if8-native-manifest.json").read_bytes())
    data, report = package.assemble(package.NATIVE_REPORT)
    assert old == report
    assert package.sha(data)=="7ca795e28231c4a9b1f4fc1b38acf38cd58c64151b126e1af4c5552da3aaa337"
