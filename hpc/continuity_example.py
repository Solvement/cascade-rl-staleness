"""Portable, CPU-only e401 interchange fixture. No model, scheduler or real attempts."""
from pathlib import Path
from unittest.mock import patch

from cascade import continuity as c
from cascade.math_pool import descriptor, order, prompts


def write_lines(path, records):
    path.write_bytes(b"".join(c.canonical(x)+b"\n" for x in records))


def schedule(stage):
    return dict(kind="SYNTHETIC", continuity="e401", phase=stage, frozen_at_ns=1,
                training_definition=c.DEFINITION, evaluation_plan={"fixture": True}, stage1_id="a"*64,
                s1_source_id="b"*64, batch=8, shared_lr=1e-5, cut_level=0, math_pool=descriptor())


def condition(p, k, seed, steps):
    return dict(stage=p["phase"], k=k, seed=seed, protocol_id=c.identity(p), s1_source_id=p["s1_source_id"],
                stage1_id=p["stage1_id"], math_pool=descriptor(), steps=steps, batch=8, microbatch=2,
                learning_rate=1e-5, beta=0.0, repeat=p["phase"] == "R", length=2048, prompt_length=1024,
                vllm_memory=.30, save_steps=8)


def failure(root, config):
    run = root/"runs"/"SYNTHETIC-failure"
    path = c.register(config, run, root/"external")
    c.bind(path, "91001")
    a = c.read(path/"registration.json")["attempt_id"]
    (path/"terminal.sacct").write_bytes(b"91001|500|BOOT_FAIL|1:0|2024-01-01T00:00:01|2024-01-01T00:00:21\n")
    (path/"review-evidence").write_bytes(b"SYNTHETIC: no batch started. One allocated node boot failure.")
    review = dict(attempt_id=a, category="scheduler", cause="BOOT_FAIL", fix="failed node excluded",
                  validation="queue and accounting verified in fixture", last_step=0, reviewed_ns=c.time_ns(),
                  allocated_seconds=20, unchanged_definition=True, released=True, queue_clear=True,
                  balance_checked=True, no_reusable_result=True)
    c.publish(path/"review.json", review)
    c.publish(path/"terminal.json", c.failure_record(path, review))


def steps(j, config, nonce, *, with_adapter=False, profile=None):
    run = j.run
    ids = order(config["seed"])
    k, repeat = config["k"], config["repeat"]
    with (run/"metrics.jsonl").open("xb") as metrics, (run/"reward_samples.jsonl").open("xb") as rewards:
        for i in range(config["steps"] if profile is None else len(profile)):
            step, lag = i+1, i%k
            wins = 32 if profile is None else profile[i]
            first = i-lag if repeat else i
            groups = []
            for g, pid in enumerate(prompts(ids, i, repeat=repeat)):
                group = first*8+g
                responses = list(range(group*8, group*8+8))
                groups.append(dict(group_id=group, exposure_ids=responses, prompt_id=pid))
                if first == i:
                    for sid in responses:
                        sample = dict(attempt_id=j.attempt, exposure_id=sid, group_id=group, prompt_id=pid,
                                      step=i-lag+1, sample=sid-(i-lag)*64, rollout=i//k+1,
                                      first_exposure_step=step, completion="synthetic-"+nonce,
                                      reward=sid%2 if profile is None else int(sid%64 < wins))
                        rewards.write(c.canonical(sample)+b"\n")
            rewards.flush()
            row = dict(attempt_id=j.attempt, step=step, k=k, seed=config["seed"], stage=config["stage"],
                       groups=groups, finite=True, rollout=i//k+1, policy_lag=lag, generation_policy_step=i-lag,
                       reuse=lag+1 if repeat else 1, learning_rate=1e-5*min(i/10, 1), entropy=1., dapo_loss=0.,
                       reward=wins/64, clip_fraction=0., grad_norm=1., ppo_ratio_mean=1., sampling_abs_logp_gap=0.,
                       sampling_kl_k3=0., is_correction_mean=1., reward_sum=float(wins), reward_count=64,
                       prompt_groups=8, dapo_tokens=64, active_tokens=64,
                       generated_tokens=0 if lag else (64 if repeat else k*64))
            raw = c.canonical(row)+b"\n"
            metrics.write(raw)
            metrics.flush()
            j.metric(step, raw)
            if step%8 == 0:
                cp = run/f"checkpoint-{step}"
                cp.mkdir()
                checkpoint = dict(attempt_id=j.attempt, step=step)
                for f in ("adapter_model.safetensors", "cascade_rollout.pt", "optimizer.pt",
                          "trainer_state.json", "scheduler.pt", "rng_state.pth"):
                    (cp/f).write_bytes(b"SYNTHETIC PLACEHOLDER ONLY")
                if with_adapter:
                    from cascade.provenance import adapter_id
                    c.publish(cp/"adapter_config.json", dict(kind="SYNTHETIC", bound=j.attempt, step=step))
                    checkpoint.update(adapter_id=adapter_id(cp), adapter=f"{run.name}/{cp.name}")
                c.publish(cp/"checkpoint.json", checkpoint)
                j.seal(step)


def complete(root, config, device, nonce="a", *, job="91002", with_adapter=False):
    run = root/"runs"/(f"SYNTHETIC-{job}-{device}" if with_adapter else f"SYNTHETIC-{device}")
    path = c.register(config, run, root/"external")
    c.bind(path, job)
    reg = c.read(path/"registration.json")
    attempt = reg["attempt_id"]
    c.batch(path, dict(SLURM_JOB_ID=job, SLURM_JOB_NAME=run.name, SLURM_JOB_ACCOUNT="cs_gy_6923-2026fa",
                       SLURM_JOB_PARTITION="c24m170-a100-2", SLURM_RESTART_COUNT="1", SLURMD_NODENAME="fixture"))
    proc = dict(c.read(path/"batch.json"), device=str(device), pid=300+device,
                process_ns=c.time_ns(), code_sha256={"train.py": "c"*64})
    c.publish(path/"process.json", proc)
    spec = dict(config, kind="SYNTHETIC", model_id=config["stage1_id"], attempt_id=attempt, cell_id=reg["cell_id"])
    c.publish(run/"run.json", spec)
    event = dict(kind="SYNTHETIC", attempt_id=attempt, cell_id=reg["cell_id"], job_id=job, resume=None,
                 steps=config["steps"], adapter_root=run.name, started_ns=c.time_ns(), status="incomplete")
    journal = c.Journal(path, run, reg, proc)
    journal.begin(dict(step=0, cursor=0, optimizer_entries=0, resume=None, scheduler_epoch=0,
                       model_id=config["stage1_id"], scheduler="1"*64, rng="2"*64,
                       adapter="3"*64, optimizer="4"*64, policy="5"*64))
    steps(journal, config, nonce, with_adapter=with_adapter)
    journal.finish()
    end = dict(event, status="complete", ended_ns=c.time_ns())
    write_lines(run/"events.jsonl", [event, end])
    c.publish(run/"execution.json", end)
    c.publish(path/"exit.json", dict(attempt_id=attempt, job_id=job, returncode=0, exit_ns=c.time_ns()))
    (path/"job.out").write_bytes(f"Job {job} SYNTHETIC-DUAL node=fixture restarts=1 UTC\n".encode())
    ledger = (
        b"91002|501|REQUEUED|0:0|2024-01-01T00:00:25|2024-01-01T00:00:30\n"
        b"91002|502|COMPLETED|0:0|2024-01-01T00:01:00|2024-01-01T00:03:00\n"
        b"91002.batch||COMPLETED|0:0|2024-01-01T00:01:01|2024-01-01T00:03:00\n"
        b"91002.extern|502|COMPLETED|0:0|2024-01-01T00:01:00|2024-01-01T00:03:01\n")
    if job != "91002":
        ledger = ledger.replace(b"91002", job.encode()).replace(b"|501|", b"|601|").replace(b"|502|", b"|602|")
    (path/"terminal.sacct").write_bytes(ledger)
    c.publish(path/"terminal.json", c.successful_record(path, run))
    return path, run


def example(root, stage="P1", ks=(1, 8), seed=101, n=48, nonce="a"):
    root.mkdir(exist_ok=False)
    (root/"runs").mkdir()
    protocol = schedule(stage)
    c.publish(root/"protocol.json", protocol)
    with patch.object(c.secrets, "token_hex", side_effect=[c.digest((nonce+str(i)).encode())[:32]
                                                         for i in range(1, len(ks)+2)]):
        def at(seconds):
            return (1704067200+seconds)*10**9
        with patch.object(c, "time_ns", side_effect=[at(0), at(22), at(23)]):
            failure(root, condition(protocol, ks[0], seed, n))
        pairs = []
        for i, k in enumerate(ks):
            timeline = [at(s) for s in (24, 62, 63, 64, 155, 159, 162)]
            if not i:
                timeline.insert(0, at(23))  # verify prior review
            with patch.object(c, "time_ns", side_effect=timeline):
                pairs.append(complete(root, condition(protocol, k, seed, n), i, nonce))
    register = c.table(root/"external")
    expected = c.publish(root/"register.json", register)
    selected = [c.select(path, run, expected) for path, run in pairs]
    c.publish(root/"SYNTHETIC.json", dict(kind="SYNTHETIC", register_id=expected, selected=selected))
    return expected, pairs


if __name__ == "__main__":
    import sys
    print(example(Path(sys.argv[1]))[0])
