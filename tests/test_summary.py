import hashlib
import json
import pytest
from pathlib import Path

from hpc.summarize import audit, read_rows, summarize


def trace(name):
    return read_rows(Path(__file__).resolve().parents[1] / f"docs/trace-{name}.jsonl")


def test_consumption_and_group_order():
    rows = trace("k8")
    assert summarize(rows, 8, peer=trace("k1"), batch=2, lr=.02)["distinct_samples"] == 256
    assert audit(trace("repeat"), 8, repeat=True, batch=2, lr=.02)[1] == 32
    rows[1]["groups"][1]["exposure_ids"][0] = 5
    with pytest.raises(ValueError, match="Group split"):
        audit(rows, 8, batch=2, lr=.02)


def test_conflicting_or_incomplete_runs():
    rows = trace("k8")
    with pytest.raises(ValueError, match="complete waves"):
        audit(rows[:-1], 8, batch=2, lr=.02)
    rows[4]["reward_sum"] = 12
    with pytest.raises(ValueError, match="reduction"):
        audit(rows, 8, batch=2, lr=.02)


def test_isolated_resume_comparison():
    from hpc.replay_diff import compare
    a = [dict(step=i//64+1, first_exposure_step=i//64+1, rollout=i//64+1, exposure_id=i,
              group_id=i//8, sample=i%64, prompt="p", prompt_id=i//8, completion="abc", reward=1)
         for i in range(1024)]
    m = [dict(step=i+1, groups=[], seed=100, reward_sum=64, grad_norm=.5, dapo_tokens=1000)
         for i in range(16)]
    b = [dict(r) for r in a]
    b[576].update(completion="ab", reward=0)
    matches, summary = compare(a, b, m, m)
    assert matches[64]["derived_seed"] == 100000876
    assert matches[0]["text"][0] == matches[0]["text"][1]
    assert summary[0]["different"] == 0 and summary[1]["down"] == 1
    assert summary[1]["first"] == dict(exposure=576, group=72, sample=0, char_offset=2)
    b[577]["reward"] = 0
    with pytest.raises(ValueError, match="identical"):
        compare(a, b, m, m)
    b[577]["sample"] = 2
    with pytest.raises(ValueError, match="identity"):
        compare(a, b, m, m)


@pytest.mark.parametrize("batch,coverage", [(8, [25, 25]), (16, [31, 19])])
def test_blind_math_two_waves(tmp_path, batch, coverage):
    from hpc.math_audit import prepare, selection

    def lines(path, entries):
        path.write_text("".join(json.dumps(r) + "\n" for r in entries), encoding="utf8")

    run = tmp_path / "synthetic"
    check = run / "checkpoint-16"
    check.mkdir(parents=True)
    data = tmp_path / "math_filtered.jsonl"
    lines(data, [dict(prompt=str(i), target="answer") for i in range(16*batch)])
    spec = dict(stage="G0", batch=batch, k=8, seed=42, domain="math", model_id="mock", repeat=False,
                data_sha256=hashlib.sha256(data.read_bytes()).hexdigest())
    (run/"run.json").write_text(json.dumps(spec))
    (run/"execution.json").write_text(json.dumps(dict(spec, job_id="mock", steps=16, status="complete")))
    (check/"checkpoint.json").write_text(json.dumps(dict(model_id="mock", step=16)))
    (check/"cascade_rollout.pt").write_bytes(b"synthetic")
    metrics = trace("k8")
    samples = []
    for t, m in enumerate(metrics):
        groups = []
        for g in range(t*batch, (t+1)*batch):
            ids = list(range(8*g, 8*g+8))
            groups.append(dict(prompt_id=g, group_id=g, exposure_ids=ids))
            for i in ids:
                samples.append(dict(prompt_id=g, prompt=str(g), target="answer", completion=str(i), reward=i%2,
                                    group_id=g, step=t//8*8+1, sample=i%(64*batch), rollout=1+t//8,
                                    first_exposure_step=t+1, exposure_id=i))
        m.update(spec, groups=groups, finite=True, reward=.5, reward_sum=4*batch, reward_count=8*batch,
                 prompt_groups=batch, learning_rate=1e-5*min(1,t/10))
    lines(run/"metrics.jsonl", metrics)
    lines(run/"reward_samples.jsonl", samples)
    private, blind = run/"mapping.json", tmp_path/"blind.json"
    args = run, data, "mock", batch, private, blind
    assert prepare(*args)["waves"] == coverage
    rows = json.loads(blind.read_bytes())
    assert {int(x["completion"]) for x in rows} == set(selection(batch))
    assert len({x["prompt"] for x in rows}) == 50
    assert all(set(x) == {"case_id", "prompt", "completion", "reference"} for x in rows)
    with pytest.raises(ValueError):
        prepare(*args)
    samples[-1]["first_exposure_step"] = 15
    lines(run/"reward_samples.jsonl", samples)
    with pytest.raises(ValueError):
        prepare(*args[:4], run/"other.json", tmp_path/"other.json")
