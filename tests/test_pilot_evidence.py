"""e409 evidence checks. All scheduler, model and scoring artifacts are synthetic."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from cascade import continuity as c, pilot_evidence as pe, register
from hpc import pilot_example as mock


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    root = tmp_path_factory.mktemp("test")/"join"
    if root.drive:
        root = Path("\\\\?\\" + str(root.resolve()))
    meta = mock.example(root)
    assert meta["snapshot_head"] == "124d32ab315151ca2f9f2575d3aa9a4358ad3facd4079f221107174ac75adf91"
    assert meta["p1_evidence_id"] == "e8eb6eaf6923850d2cf1a5af7b5c3ea71fdf302c12518cc766de16c6fa5b9180"
    return root, meta


def test_verified_joins_and_changed_gains(packet, monkeypatch):
    root, meta = packet
    base = root/"evidence"
    main = c.read(root/"derived.json")
    p = dict(main, stage1_id="a"*64, s1_source_id="b"*64, shared_lr=1e-5)
    for name, field in (("PROTOCOL", "protocol_id"), ("EVIDENCE", "p1_evidence_id"), ("REGISTER", "register_id")):
        monkeypatch.setenv("CASCADE_P1_"+name+"_ID", meta[field])
    pe.bound(p)
    for field in ("s1_source_id", "stage1_id"):
        with pytest.raises(ValueError, match="anchor"):
            pe.bound(dict(p, **{field: "d"*64}))
    bad = deepcopy(p)
    bad["p1"][0]["gain_pp"] += 1
    with pytest.raises(ValueError, match="substitution"):
        pe.bound(bad)
    pilot = base/"p1"/meta["protocol_id"]
    original = c.read(pilot/"protocol.json")
    with pytest.raises(ValueError, match="incompatible evidence"):
        fake, records = mock.contract()
        monkeypatch.setattr(pe, "FROZEN", fake)
        pe.collect(pilot, root/"runs", base/"stage2", meta["snapshot_head"], original,
                   records, None, mock.score, str)


def test_rehashed_panel(packet, monkeypatch, tmp_path):
    import shutil
    root, meta = packet
    folder = tmp_path/"panel"
    shutil.copytree(root/meta["p1_evals"][0], folder)
    main = c.read(root/"derived.json")["p1_evidence"]
    record = main["cells"][0]
    frozen, records = mock.contract()
    monkeypatch.setattr(pe, "FROZEN", frozen)
    binding = {k: record[k] for k in ("cell_id", "attempt_id", "terminal_id", "snapshot_id", "register_id")}
    def check():
        return pe.panel(folder, None, records, main["stage1_id"], main["s1_source_id"], binding,
                        record["adapter_id"], mock.score, str)
    assert check()["math_correct"] == 220
    raw = (folder/"traces.jsonl").read_bytes().splitlines(keepends=True)
    meta = c.read(folder/"summary.json")
    for field in ("order", "attempt_id", "s1_source_id", "score"):
        data = list(raw)
        if field == "order":
            data[541], data[542] = data[542], data[541]
        elif field == "score":
            data[541] = data[541].replace(b"SYNTHETIC PASS", b"SYNTHETIC FAIL")
        else:
            data[541] = c.canonical(dict(json.loads(data[541]), **{field: "9"*64}))+b"\n"
        (folder/"traces.jsonl").write_bytes(b"".join(data))
        (folder/"summary.json").write_bytes(c.canonical(dict(meta, traces_sha256=c.digest(b"".join(data)))))
        with pytest.raises(ValueError, match="identity or score"):
            check()


def test_unsealed_tail_and_snapshot_prefix(packet):
    root, meta = packet
    archive = root/"evidence"/"registers"
    active = root/"evidence"/"stage2"
    head = meta["snapshot_head"]
    latest = meta["register_id"]
    observations, _ = register.chain(archive, head)
    first = next(iter(observations))
    assert register.resolve(first, head, active, archive)[1] == observations[first]
    with pytest.raises(ValueError, match="head"):
        register.chain(archive, observations[first])
    with pytest.raises(ValueError, match="truncated"):
        register.resolve(first, head, archive/first/"external", archive)
    before = c.read(archive/first/"register.json")
    after = c.read(archive/latest/"register.json")
    for change in ("drop", "edit", "add"):
        bad = deepcopy(after)
        idx = next(i for i, r in enumerate(bad["attempts"]) if "review.json" in r["files"])
        if change == "drop":
            bad["attempts"].pop(idx)
        else:
            bad["attempts"][idx]["files"]["extra" if change == "add" else "review.json"] = "0"*64
        with pytest.raises(ValueError, match="extension"):
            register.extend(before, bad)


def test_distinguish_failure_modes(tmp_path):
    parent = ["1", "9", "FAILED", "1:0"]
    request = dict(cause="cuda_oom", category="engineering")
    event = dict(status="crashed", error_type="OutOfMemoryError")
    assert c.disposition(parent, tmp_path, request, event) == "unresolved"
    for name, key in (("job.out", "log"), ("failure-execution.json", "execution"),
                      ("review-evidence", "diagnosis"), ("repair.diff", "fix"), ("validation.log", "validation")):
        data = b"CUDA out of memory" if key == "log" else c.canonical(event)
        (tmp_path/name).write_bytes(data)
        request[key+"_sha256"] = c.digest(data)
    assert c.disposition(parent, tmp_path, request, event) == "technical_failure"
    assert c.disposition(parent, tmp_path, request, dict(event, status="nonfinite")) == "algorithm_outcome"
    assert c.disposition(parent, tmp_path, dict(request, cause="filesystem"), event) == "unresolved"
    (tmp_path/"repair.diff").write_bytes(b"substitution")
    assert c.disposition(parent, tmp_path, request, event) == "unresolved"


def test_collapse_prefix_overrides_technical():
    rows = [dict(step=i, reward_sum=64 if i <= 8 else 0, reward_count=64) for i in range(1, 49)]
    assert not pe.collapsed_prefix(rows[:31]) and pe.collapsed_prefix(rows[:32])
    assert pe.collapse(rows)
    assert not pe.collapse([dict(r, reward_sum=0) for r in rows])
    with pytest.raises(ValueError, match="denominator"):
        pe.collapse([dict(r, reward_count=32) for r in rows])
