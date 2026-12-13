import json

import pytest

from hpc import if8_batch as gate


def sample(i):
    return dict(step=1, prompt_id=i // 8, group_id=i // 8, exposure_id=i, reward=i % 2,
                completion="Hello", target='{"func_name": "validate_no_commas"}')


def metric():
    mem = {k: 28 * 2**30 for k in ("before_wake", "weights_awake", "after_weight_sync", "kv_awake",
                                  "after_generate", "after_sleep")}
    return dict(step=1, k=1, seed=100, policy_lag=0, finite=True, loss=0.0, entropy=1.0,
                sampling_kl_k3=0.01, dapo_loss=0.0, reward=0.5, grad_norm=0.01,
                reward_sum=32, reward_count=64, prompt_groups=8, learning_rate=0,
                generated_tokens=512, active_tokens=512, generated_tokens_per_second=20,
                step_elapsed_seconds=30, step_generated_tokens_per_second=17,
                reference_check_samples=8, reference_check_max_abs=0.0,
                reference_post_update_verified=False,
                generation_memory=mem, peak_reserved_memory_bytes=20 * 2**30,
                groups=[dict(exposure_ids=list(range(i*8, i*8+8)), prompt_id=i) for i in range(8)])


def test_gate_and_fixed_selection(tmp_path):
    trace = gate.Trace(tmp_path)
    (tmp_path / "reward_samples.jsonl").write_text("".join(json.dumps(sample(i)) + "\n" for i in range(64)))
    (tmp_path / "metrics.jsonl").write_text(json.dumps(metric()) + "\n")
    trace.update()
    trace.update()
    assert len(trace.samples) == 64 and len(trace.metrics) == 1
    chosen = [json.loads(x) for x in (tmp_path / "audit50.jsonl").read_text().splitlines()]
    assert [r["exposure_id"] for r in chosen] == list(range(50))
    assert all(r["checker_input"] == "Hello" and r["constraint"]["func_name"] for r in chosen)
    with pytest.raises(RuntimeError, match="Incomplete"):
        trace.update(final=True)


def test_zero_broken_nonfinite_and_memory():
    rows = [sample(i) for i in range(64)]
    for change in (dict(loss=None), dict(grad_norm=float("nan")), dict(prompt_groups=7),
                   dict(peak_reserved_memory_bytes=(gate.CAP_MIB+1)*2**20)):
        with pytest.raises(RuntimeError):
            gate.check_step({**metric(), **change}, 1, rows)
    with pytest.raises(RuntimeError):
        gate.audit_group([{**r, "reward": 0} for r in rows], 0)
    rows[7]["prompt_id"] = 3
    with pytest.raises(RuntimeError):
        gate.audit_group(rows, 0)


def test_diagnostic_command():
    cmd = gate.command("diagnostic", "pinned")
    for flag, value in (("--steps", "8"), ("--save-steps", "8"), ("--seed", "100"), ("--batch", "8"),
                        ("--length", "2048"), ("--stage", "G0"), ("--domain", "if"),
                        ("--learning-rate", "1e-5"), ("--k", "1"), ("--microbatch", "2")):
        assert cmd[cmd.index(flag) + 1] == value
    assert "--resume" not in cmd and "--full" not in cmd
