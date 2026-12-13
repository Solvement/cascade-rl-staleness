import json
from types import SimpleNamespace as NS

import pytest

from cascade import continuity as c
from cascade.protocol import validate_stage2
from hpc.continuity_example import example, write_lines


@pytest.fixture(scope="module")
def twin(tmp_path_factory):
    return example(tmp_path_factory.mktemp("exchange")/"example")


def test_registration_and_selection(twin, tmp_path):
    expected, pairs = twin
    assert expected == "aff553a33ed43b07610fe9b50b508dd3a8b1f48164fb94d5ff4c77a4aaec5647"
    path, run = pairs[0]
    root = path.parent.parent
    original = c.read(path/"registration.json")
    assert c.select(path, run, expected) == original["attempt_id"]
    assert original["ordinal"] == 2 and c.table(root)["count"] == 3
    assert {c.read(p/"process.json")["device"] for p, _ in pairs} == {"0", "1"}
    with pytest.raises(ValueError, match="selected"):
        c.register(original["cell"], tmp_path/"another", root)
    with pytest.raises(ValueError, match="fresh output"):
        c.register(original["cell"], run, tmp_path/"other")
    with pytest.raises(ValueError, match="snapshot"):
        c.select(path, run, c.identity(c.table(root)["attempts"][:-1]))


@pytest.mark.parametrize("stage", ["P1", "I1", "I2", "R", "G0"])
def test_reject_before_loading(stage, monkeypatch):
    from cascade.train import CascadeTrainer, parse_args
    with pytest.raises(ValueError, match="resume"):
        validate_stage2(NS(stage=stage, resume=True))
    stub = NS(run_spec=dict(stage=stage, math_pool={}))
    with pytest.raises(ValueError, match="checkpoint"):
        CascadeTrainer._load_from_checkpoint(stub, "missing")
    cli = ["--domain", "math", "--data", "x", "--output", "y", "--stage", stage,
           "--model", "m", "--stage1-id", "i", "--protocol", "p", "--protocol-id", "j"]
    with pytest.raises(SystemExit):
        parse_args(cli+["--resume"])
    monkeypatch.setenv("RESUME", "1")
    with pytest.raises(SystemExit):
        parse_args(cli)


def test_g0_two_waves_and_restarts(tmp_path):
    expected, ((path, run),) = example(tmp_path/"waves", "G0", (8,), 42, 16)
    c.select(path, run, expected)
    rows = (run/"metrics.jsonl").read_bytes().splitlines(keepends=True)
    assert [json.loads(r)["policy_lag"] for r in rows] == list(range(8))*2
    assert len((run/"reward_samples.jsonl").read_bytes().splitlines()) == 1024
    (run/"metrics.jsonl").write_bytes(b"".join(rows[:8]+[rows[7]]+rows[9:]))
    with pytest.raises(ValueError, match="metric"):
        c.select(path, run, expected)
    (run/"metrics.jsonl").write_bytes(b"".join(rows))
    cp = run/"checkpoint-8"/"scheduler.pt"
    raw = cp.read_bytes()
    cp.write_bytes(raw+b"x")
    with pytest.raises(ValueError, match="independently"):
        c.select(path, run, expected)
    cp.write_bytes(raw)
    events = list(map(json.loads, (run/"events.jsonl").read_bytes().splitlines()))
    write_lines(run/"events.jsonl", [events[0], dict(events[0], resume="checkpoint-8"), events[1]])
    with pytest.raises(ValueError, match="resume"):
        c.select(path, run, expected)
    write_lines(run/"events.jsonl", events)
    with pytest.raises(ValueError, match="entered"):
        c.batch(path, dict(SLURM_JOB_ID="91002", SLURM_JOB_NAME=run.name,
                           SLURM_JOB_ACCOUNT="cs_gy_6923-2026fa", SLURM_JOB_PARTITION="c24m170-a100-2",
                           SLURM_RESTART_COUNT="2", SLURMD_NODENAME="fixture"))
    with pytest.raises(ValueError, match="repeated"):
        c.successful_record(path, run)


def test_same_cell_splice_step64_and_relabel(tmp_path):
    expected, ((p, r),) = example(tmp_path/"a", "I1", (4,), 5, 144)
    _, ((q, s),) = example(tmp_path/"b", "I1", (4,), 5, 144, "b")
    assert p.parent.name == q.parent.name
    attempts = [c.read(t/"registration.json")["attempt_id"] for t in (p, q)]
    assert attempts[0] != attempts[1]
    def splice(name, n):
        a, b = [(root/name).read_bytes().splitlines(keepends=True) for root in (r, s)]
        (r/name).write_bytes(b"".join(a[:n]+b[n:]))
    splice("metrics.jsonl", 64)
    splice("reward_samples.jsonl", 64*64)
    with pytest.raises(ValueError, match="foreign"):
        c.select(p, r, expected)
    for name in ("metrics.jsonl", "reward_samples.jsonl"):
        (r/name).write_bytes((r/name).read_bytes().replace(attempts[1].encode(), attempts[0].encode()))
    with pytest.raises(ValueError, match="step 65"):
        c.select(p, r, expected)
    # Even a rewritten local chain cannot match its independent complete register.
    (p/"step-065.json").write_bytes((q/"step-065.json").read_bytes())
    with pytest.raises(ValueError, match="snapshot"):
        c.select(p, r, expected)


def test_r_and_missing_last_attempt(tmp_path):
    expected, ((path, run),) = example(tmp_path/"repeat", "R", (8,), 1, 144)
    c.select(path, run, expected)
    assert c.read(path/"step-008.json")["reward_step"] == 1
    assert c.read(path/"step-009.json")["reward_step"] == 9
    path.rename(tmp_path/"withheld")
    with pytest.raises(ValueError, match="snapshot"):
        c.select(path, run, expected)


def test_conflicting_devices_and_nontechnical_failure(tmp_path):
    _, pairs = example(tmp_path/"dual")
    path = pairs[0][0]
    failed = path.parent/"000001"
    review = c.read(failed/"review.json")
    for alteration in ({"category": "low_score"}, {"category": "nonfinite"}, {"queue_clear": False},
                       {"unchanged_definition": False}, {"released": False}):
        with pytest.raises(ValueError, match="nontechnical"):
            c.failure_record(failed, dict(review, **alteration))
    (path/"process.json").write_bytes(c.canonical(dict(c.read(path/"process.json"), device="1")))
    with pytest.raises(ValueError, match="duplicate GPU"):
        c.table(path.parent.parent)


def test_pilot_freeze_no_future_results(tmp_path, monkeypatch):
    from cascade import protocol
    from hpc.continuity_example import condition
    monkeypatch.setattr(protocol, "require_stage1", lambda *a, **k: None)
    monkeypatch.setenv("CASCADE_S1_SOURCE_ID", "b"*64)
    path = tmp_path/"pilot.json"
    key = protocol.freeze_pilot(path, phase="P1", stage1_id="a"*64, stage1_model=tmp_path,
                                evaluation_plan={"panel": "synthetic"})
    p = c.read(path)
    monkeypatch.setattr(c, "time_ns", lambda: p["frozen_at_ns"]+1)
    config = condition(p, 8, 101, 48)
    args = NS(**config, resume=False)
    assert "p1" not in p and "grid_pp" not in p and key == args.protocol_id and c.cell(args, p) == config
    later = dict(p, p1=[])
    args.protocol_id = c.identity(later)
    with pytest.raises(ValueError, match="pilot"):
        c.cell(args, later)


def test_duplicate_and_dirty_start(tmp_path, monkeypatch):
    from hpc.continuity_example import condition, schedule
    monkeypatch.chdir(tmp_path)
    run = tmp_path/"runs"/"probe"
    run.parent.mkdir()
    cfg = condition(schedule("G0"), 8, 42, 16)
    path = c.register(cfg, run)
    env = dict(SLURM_JOB_ID="91003", SLURM_JOB_NAME=run.name, SLURM_JOB_ACCOUNT="cs_gy_6923-2026fa",
               SLURM_JOB_PARTITION="c12m85-a100-1", SLURM_RESTART_COUNT="0", SLURMD_NODENAME="fixture",
               CASCADE_ATTEMPT=str(path), CUDA_VISIBLE_DEVICES="0")
    c.batch(path, env)
    c.bind(path, "91003")
    with pytest.raises(ValueError, match="active"):
        c.register(cfg, run.parent/"new")
    (run/"old").touch()
    with pytest.raises(ValueError, match="empty"):
        c.enter(cfg, run, env)
    (run/"old").unlink()
    monkeypatch.setattr(c, "file_sha256", lambda p: "a"*64)
    j = c.enter(cfg, run, env)
    with pytest.raises(ValueError, match="already entered"):
        c.enter(cfg, run, env)
    with pytest.raises(ValueError, match="initial"):
        j.begin(dict(optimizer_entries=1, step=0, cursor=0))
