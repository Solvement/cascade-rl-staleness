"""Tiny-content SYNTHETIC test archives. No simulation is accepted as a live pilot."""

from hashlib import sha256
import json

from .common import PILOT, SPARSE_STEPS, STEPS, digest, file_hash, identity, read
from .panels import CORE, FULL, HOLDOUTS, roster_field


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf8")


def append(stream, obj):
    stream.write(json.dumps(obj, separators=(",", ":")) + "\n")


def fixture(root, pairs=2, *, sparse=False):
    revision = "4f8b1d34ffe4f6440b4ed5a14af16b22699e8546"
    score = dict(
        schema="cascade-ifeval-e440-v1",
        google_revision=revision,
        synthetic=True,
        rule_sha256="e4ca5ed25d2b69d2568be3a3746f48d328ceab14fd76da7a7a5131df583f8af8",
        draws_sha256="ee72239b9c2178ec7df32f87d6d1d5e1bf1100d3609addceb4d5842f1ec58686",
        langdetect_seed=0,
        draws=[
            dict(
                key=k,
                prompt_position_one_based=pos,
                instruction_position_one_based=i,
                raw_choice=raw,
                letter=raw.lower(),
                sha256=sha256(f"{revision}|{k}".encode()).hexdigest(),
            )
            for k, pos, i, raw in [(1122, 20, 2, "t"), (1129, 23, 1, "V")]
        ],
    )
    plan = dict(
        pilot=PILOT,
        kind="SYNTHETIC",
        synthetic=True,
        pairs=pairs,
        ks=[1, 4],
        seeds=list(range(1, pairs + 1)),
        order_seed=20261213,
        execution_order=[f"I1-k{k}-s{s}" for s in range(1, pairs + 1) for k in (4, 1)],
        base_model_id=digest("SYNTHETIC base"),
        math_pool="SYNTHETIC",
        ifeval_protocol_id=digest(score),
        steps=144,
        s1_steps=96,
        batch=8,
        save_steps=8,
        eval_steps=list(STEPS),
        learning_rate=1e-5,
        s1_seed=100,
        generations=8,
        required_gain=28,
        matched=False,
    )
    if sparse:
        plan.update(schedule="sparse", eval_steps=list(SPARSE_STEPS))
    plan["protocol_id"] = digest(plan)
    put(root / "protocol.json", plan)
    put(root / "evidence/freeze.json", {"protocol_id": plan["protocol_id"]})
    put(root / "ifeval_protocol.json", score)
    return plan


def adapter_files(name, step):
    return {
        file: digest([name, step, file])
        for file in ("adapter_config.json", "adapter_model.safetensors")
    }


def write_train(root, name, ident):
    path = root / "runs" / name
    k = ident["k"]
    steps = 96 if name == "S1" else 144
    proof = root / "evidence" / "runs" / name
    attempt = ident["attempt_id"]
    cell = dict(ident, batch=8, steps=steps, repeat=False, learning_rate=1e-5)
    reg = dict(cell=cell, cell_id=digest(cell), attempt_id=attempt)
    process = dict(attempt_id=attempt)
    put(proof / "registration.json", reg)
    put(proof / "process.json", process)
    put(
        path / "run.json",
        dict(cell, cell_id=digest(cell), resume=None, math_pool="SYNTHETIC"),
    )
    start = dict(
        process=process,
        registration_id=digest(reg),
        run_sha256=file_hash(path / "run.json"),
        initial=dict(
            resume=None,
            step=0,
            scheduler_epoch=0,
            optimizer_entries=0,
            cursor=0,
            model_id=ident["model_id"],
        ),
    )
    put(proof / "start.json", start)
    event = dict(ident, steps=steps, status="complete", resume=None)
    put(path / "execution.json", event)
    with (path / "events.jsonl").open("w") as f:
        append(f, dict(event, status="incomplete"))
        append(f, event)
    with (
        (path / "metrics.jsonl").open("w") as metrics,
        (path / "reward_samples.jsonl").open("w") as samples,
    ):
        for t in range(steps):
            groups = []
            for j in range(8):
                gid = t * 8 + j
                ids = list(range(8 * gid, 8 * gid + 8))
                groups.append(dict(group_id=gid, prompt_id=gid, exposure_ids=ids))
                for i, uid in enumerate(ids):
                    append(
                        samples,
                        dict(
                            step=t - t % k + 1,
                            first_exposure_step=t + 1,
                            group_id=gid,
                            prompt_id=gid,
                            exposure_id=uid,
                            attempt_id=attempt,
                            sample=t % k * 64 + j * 8 + i,
                            rollout=t // k + 1,
                            reward=int(j < 2 and i == 0),
                        ),
                    )
            append(
                metrics,
                dict(
                    **ident,
                    step=t + 1,
                    finite=True,
                    repeat=False,
                    reuse=1,
                    generation_policy_step=t - t % k,
                    policy_lag=t % k,
                    reward_count=64,
                    reward_sum=2,
                    reward=2 / 64,
                    prompt_groups=8,
                    active_groups=2,
                    frac_reward_zero_std=0.75,
                    groups=groups,
                    step_elapsed_seconds=1 + t % k,
                ),
            )
    files = {f.name: file_hash(f) for f in path.iterdir() if f.name != "terminal.json"}
    previous = digest(start)
    with (path / "reward_samples.jsonl").open("rb") as samples:
        for step, raw in enumerate(
            (path / "metrics.jsonl").read_bytes().splitlines(keepends=True), 1
        ):
            checksum = None
            if step % 8 == 0:
                inventory = {
                    **adapter_files(name, step),
                    "checkpoint.json": digest([name, step]),
                }
                files.update(
                    {f"checkpoint-{step}/{k}": v for k, v in inventory.items()}
                )
                checksum = digest(inventory)
            batch = b"".join(samples.readline() for _ in range(64))
            link = dict(
                attempt_id=attempt,
                step=step,
                reward_step=step,
                metric_sha256=sha256(raw).hexdigest(),
                rewards_sha256=sha256(batch).hexdigest(),
                checkpoint_sha256=checksum,
                previous=previous,
            )
            put(proof / f"step-{step:03d}.json", link)
            previous = digest(link)
    put(proof / "end.json", dict(attempt_id=attempt, steps=steps, last=previous))
    put(
        path / "terminal.json",
        dict(
            ident,
            status="complete",
            returncode=0,
            elapsed_seconds=steps * 4,
            registration_id=digest(reg),
            verified_steps=steps,
            first_collapse=None,
            journal_head=previous,
            files=files,
        ),
    )
    return checksum


def finish(path, ident):
    files = {f.name: file_hash(f) for f in path.iterdir() if f.name != "terminal.json"}
    put(
        path / "terminal.json",
        dict(ident, status="complete", returncode=0, elapsed_seconds=1.0, files=files),
    )


def write_panel(root, plan, name, ident, step, correct, math):
    path = root / "eval" / name / f"{step:03d}"
    path.mkdir(parents=True, exist_ok=True)
    trace = path / "traces.jsonl"
    adapter = digest(adapter_files(name, step)) if step else None
    key = plan["ifeval_protocol_id"]
    metrics = {}
    with trace.open("w", encoding="utf8", newline="\n") as stream:
        for task, size in (FULL if step in (0, 144) else CORE).items():
            total = 0
            roster = sha256()
            for i in range(size):
                row = dict(
                    id=str(i), prompt="SYNTHETIC", benchmark=task, correct=i < math
                )
                if task == "ifeval":
                    number = [1122, 1129][i] if i < 2 else i
                    text = ""
                    if i == 0:
                        text = "tttt####" if name == "base" else ""
                        bits = [True, bool(text)]
                    elif i == 1:
                        text = "vvvvvv" if name != "base" else ""
                        # Hold t/v fixed while the two seeds react to different
                        # alternative characters in the shared 676 scenarios.
                        if step == 144 and ident["k"] == 4:
                            text += ("a" if ident["seed"] == 1 else "b") * 6 + "!" * 6
                        bits = [bool(text), True]
                    else:
                        bits = [i < correct + 1] + [True] * (i < 293)
                    row.update(
                        id=str(number),
                        key=number,
                        answer=text,
                        response=text,
                        correct=all(bits),
                        ifeval_protocol_id=key,
                        raw_response_sha256=sha256(text.encode()).hexdigest(),
                        instruction_correct=bits,
                        instruction_ids=["x"] * len(bits),
                        kwargs=[{}] * len(bits),
                    )
                elif task == "ifbench":
                    row.update(
                        key=i,
                        instruction_ids=["x"],
                        kwargs=[{}],
                        instruction_correct=[i < math],
                    )
                else:
                    row.update(target="SYNTHETIC")
                    if task == "mmlu_redux":
                        row["subject"] = "SYNTHETIC"
                append(stream, row)
                total += row["correct"]
                roster.update(roster_field(task, row))
            metrics[task] = dict(
                n=size,
                correct=total,
                accuracy=total / size,
                dataset_sha256=roster.hexdigest(),
            )
    fingerprint = file_hash(trace)
    shared = dict(ident, step=step, adapter_id=adapter)
    put(path / "ifeval_protocol.json", read(root / "ifeval_protocol.json"))
    proof = dict(
        schema="ifeval-replay-e440-v1",
        prompts=541,
        instructions=834,
        ifeval_protocol_id=key,
        traces_sha256=fingerprint,
    )
    put(
        path / "summary.json",
        dict(
            shared,
            metrics=metrics,
            temperature=0,
            enable_thinking=False,
            max_new_tokens=2048,
            decode_seed=42,
            pilot_complete=True,
            panel_scope="full" if step in (0, 144) else "core",
            panel_role="endpoint" if step in (0, 144) else "cadence",
            panel_complete=step in (0, 144),
            formal=False,
            traces_sha256=fingerprint,
            ifeval_protocol_id=key,
            ifeval_replay=proof,
        ),
    )
    if name != "base":
        banks = {}
        ref = root / "bank" / "reference.json"
        if name == "S1":
            domains = {}
            for domain in ("math", "if"):
                value = dict(
                    domain=domain,
                    model_id=ident["model_id"],
                    s1_source_id=ident["s1_source_id"],
                    responses=1024,
                    holdout_sha256=HOLDOUTS[domain],
                    token_sha256=digest([domain, "tokens"]),
                    rows_sha256=digest([domain, "rows"]),
                )
                domains[domain] = dict(value, bank_id=digest(value))
            put(
                ref,
                dict(
                    ident,
                    domain_banks=domains,
                    sampling_seed=42,
                    num_prompts_per_domain=256,
                    responses_per_prompt=4,
                ),
            )
            finish(ref.parent, ident)
        domains = read(ref)["domain_banks"]
        for domain, n in (("math", 4096), ("if", 8192)):
            banks[domain] = dict(
                domain=domain,
                n_responses=1024,
                n_active_tokens=n,
                bank_id=domains[domain]["bank_id"],
                s1_source_id=ident["s1_source_id"],
                forward_kl_nats_sum=step,
                forward_kl_nats_per_active_token=step / n,
            )
        put(
            path / "kl.json",
            dict(
                shared,
                metrics=banks,
                scope="dual",
                formal=False,
                estimator="exact",
                bank_reference_sha256=file_hash(ref),
            ),
        )
    finish(path, shared)


def start(root, plan, gain=28):
    base = plan["base_model_id"]
    pid = plan["protocol_id"]
    write_panel(
        root,
        plan,
        "base",
        identity(plan, "base", None, None, base, None, pid),
        0,
        372,
        100,
    )
    run = identity(plan, "S1", 1, 100, base, None, "SYNTHETIC-S1")
    checksum = write_train(root, "S1", run)
    fingerprint = {"SYNTHETIC": digest("SYNTHETIC merged")}
    model = digest(fingerprint)
    source = dict(
        protocol_id=pid,
        base_model_id=base,
        model_id=model,
        attempt_id=run["attempt_id"],
        checkpoint_sha256=checksum,
        terminal_sha256=file_hash(root / "runs/S1/terminal.json"),
    )
    sid = digest(source)
    merged = dict(run, model_id=model, s1_source_id=sid)
    put(
        root / "merged/merge.json",
        dict(
            merged,
            model_sha256=fingerprint,
            adapter_id=digest(adapter_files("S1", 96)),
            examples=8,
            merged_to_reload_max_abs=0.0,
            repeat_max_abs=0.0,
            s1_source=source,
        ),
    )
    finish(root / "merged", merged)
    write_panel(
        root,
        plan,
        "S1",
        dict(run, model_id=model, s1_source_id=sid),
        0,
        372 + gain,
        120,
    )
    put(
        root / "eval/S1/000/gate.json",
        dict(
            base_correct=372,
            s1_correct=372 + gain,
            required_gain=28,
            gain_count=gain,
            base_summary_id=digest(read(root / "eval/base/000/summary.json")),
            s1_summary_id=digest(read(root / "eval/S1/000/summary.json")),
            protocol_id=pid,
            s1_source_id=sid,
            ifeval_protocol_id=plan["ifeval_protocol_id"],
            n=541,
            passed=gain >= 28,
        ),
    )
    finish(root / "eval/S1/000", dict(merged, step=0, adapter_id=None))
    return model, sid


def arm(root, plan, model, source, k, seed):
    name = f"I1-k{k}-s{seed}"
    ident = identity(plan, "I1", k, seed, model, source, "SYNTHETIC-" + name)
    write_train(root, name, ident)
    for step in plan["eval_steps"][1:]:
        write_panel(
            root,
            plan,
            name,
            ident,
            step,
            390 - (2 * seed if k == 4 else 0),
            130 + k + seed,
        )
