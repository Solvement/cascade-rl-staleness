"""e409. The same synthetic mid-run timeout with and without an earlier M6 event."""
from unittest.mock import patch

import pytest

from cascade import continuity as c
from hpc import continuity_example as sim


def timeout(root, profile, damage=False):
    (root/"runs").mkdir()
    config = sim.condition(sim.schedule("P1"), 1, 102, 48)
    steps = sim.steps
    def interrupt(j, cfg, nonce, **kw):
        steps(j, cfg, nonce, profile=profile)
        event = dict(kind="SYNTHETIC", attempt_id=j.attempt, cell_id=j.reg["cell_id"], job_id="91002",
                     status="incomplete", steps=48, adapter_root=j.run.name, resume=None, started_ns=c.time_ns())
        c.publish(j.run/"execution.json", event)
        sim.write_lines(j.run/"events.jsonl", [event])
        if damage:
            (j.run/"reward_samples.jsonl").write_bytes(b"")
        raise TimeoutError()
    times = [(1704067200+s)*10**9 for s in (24, 62, 63, 64, 64)]
    with patch.object(c, "time_ns", side_effect=times), patch.object(sim, "steps", interrupt), pytest.raises(TimeoutError):
        sim.complete(root, config, 0)
    path = root/"external"/c.identity(config)/"000001"
    run = root/"runs"/"SYNTHETIC-0"
    review = dict(attempt_id=c.read(path/"registration.json")["attempt_id"], category="scheduler",
                  cause="TIMEOUT", fix="longer time", validation="verified", last_step=len(profile),
                  reviewed_ns=c.time_ns(), allocated_seconds=125, unchanged_definition=True, released=True,
                  queue_clear=True, balance_checked=True, no_reusable_result=True)
    c.publish(root/"review", review)
    (root/"proof").write_bytes(b"SYNTHETIC time limit")
    (root/"log").write_bytes(b"Job 91002 SYNTHETIC-0 node=fixture restarts=1 UTC\n")
    (root/"sacct").write_bytes(
        b"91002|501|REQUEUED|0:0|2024-01-01T00:00:25|2024-01-01T00:00:30\n"
        b"91002|502|TIMEOUT|0:0|2024-01-01T00:01:00|2024-01-01T00:03:00\n"
        b"91002.batch||CANCELLED|0:15|2024-01-01T00:01:01|2024-01-01T00:03:00\n")
    c.close_attempt(path, run, root/"sacct", root/"log", root/"review", root/"proof")
    return path, config, c.read(path/"terminal.json")


@pytest.mark.parametrize("tail,damage,want", [
    ([0]*24, False, "algorithm_outcome"),
    ([0]*23, False, "technical_failure"),
    ([16]*24, False, "technical_failure"),
    ([0]*24, True, "unresolved"),
])
def test_timeout_after_prefix(tmp_path, tail, damage, want):
    path, config, terminal = timeout(tmp_path, [32]*8+tail, damage)
    assert terminal["outcome"] == want
    if want == "technical_failure":
        assert c.register(config, tmp_path/"retry", tmp_path/"external").name == "000002"
    else:
        with pytest.raises(ValueError):
            c.register(config, tmp_path/"retry", tmp_path/"external")
        if want == "algorithm_outcome":
            assert terminal["first_collapse"] == 32
        # Reconstruct the incomplete classification of a legacy producer.
        old = dict(terminal, outcome="technical_failure")
        old.pop("first_collapse", None)
        (path/"terminal.json").write_bytes(c.canonical(old))
        with pytest.raises(ValueError, match="history"):
            c.history(tmp_path/"external", c.identity(config))
        with pytest.raises(ValueError):
            c.register(config, tmp_path/"another", tmp_path/"external")
