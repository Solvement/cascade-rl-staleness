"""Read measured optimizer steps and independently tally binary reward groups."""

from hashlib import sha256
from math import isclose
from statistics import mean

from .common import check, clean, digest, file_hash, lines, match, number, read

# Ordered zero-based positions from the e352 sampler, 144 disjoint updates.
PROMPT_ORDER = {
    1: "b8307886f003d1c31d9ab28436586b50682c1eca75a88fa971b2d9df9355ecd9",
    2: "6798ed2bc7d8c5f0d29db9988c64045f2aa01ec4bf0cc6a16fda051c8c2194c5",
    3: "bf6f6d63ae919a82f3dad8f2245c62fbaf5a616b6a1a96f894819ed146c7ea73",
}


def fraction(mixed, count):
    return dict(mixed=mixed, groups=count, fraction=mixed / count if count else None)


def training(directory, identity, steps):
    k = identity["k"]
    times, prompt_order, active = [], [], []
    hits = 0
    rows = lines(directory / "reward_samples.jsonl")
    for t, metric in enumerate(lines(directory / "metrics.jsonl"), 1):
        check(t <= steps, "extra optimizer step")
        # A k=4 rollout is generated at once, then exposed in four disjoint blocks.
        lag = (t - 1) % k
        generated = t - 1 - lag
        clean(metric)
        match(metric, identity, optional=True)
        match(
            metric,
            {
                field: identity[field]
                for field in ("attempt_id", "stage", "k", "seed", "model_id")
            },
        )
        match(
            metric,
            dict(
                step=t,
                finite=True,
                repeat=False,
                reuse=1,
                generation_policy_step=generated,
                policy_lag=lag,
                reward_count=64,
                prompt_groups=8,
            ),
        )
        check(
            number(metric.get("step_elapsed_seconds"))
            and metric["step_elapsed_seconds"] > 0,
            "missing step timing",
        )
        times.append(metric["step_elapsed_seconds"])
        groups = metric["groups"]
        check(isinstance(groups, list) and len(groups) == 8, "wrong group count")
        total = mixed = 0
        for index, group in enumerate(groups):
            gid = 8 * (t - 1) + index
            ids = list(range(gid * 8, gid * 8 + 8))
            pid = group["prompt_id"]
            check(
                type(pid) is int
                and pid >= 0
                and type(group["group_id"]) is int
                and group["group_id"] == gid
                and group["exposure_ids"] == ids
                and all(type(x) is int for x in group["exposure_ids"]),
                "bad prompt group",
            )
            prompt_order.append(pid)
            correct = 0
            for exposure in ids:
                row = next(rows, None)
                check(row is not None, "missing reward sample")
                clean(row)
                match(row, identity, optional=True)
                match(
                    row,
                    dict(
                        step=generated + 1,
                        first_exposure_step=t,
                        group_id=gid,
                        prompt_id=pid,
                        exposure_id=exposure,
                        sample=exposure - generated * 64,
                        rollout=(t - 1) // k + 1,
                        attempt_id=identity["attempt_id"],
                    ),
                )
                value = row["reward"]
                check(number(value) and value in (0, 1), "invalid binary reward")
                correct += int(value)
            mixed += 0 < correct < 8
            total += correct
        check(
            type(metric["active_groups"]) is int
            and mixed == metric["active_groups"]
            and number(metric["reward_sum"])
            and total == metric["reward_sum"]
            and number(metric["reward"])
            and isclose(total / 64, metric["reward"])
            and number(metric["frac_reward_zero_std"])
            and isclose(1 - mixed / 8, metric["frac_reward_zero_std"]),
            "group/reward statistics disagree with original samples",
        )
        hits += total
        active.append(mixed)
    check(
        len(times) == steps and next(rows, None) is None,
        "incomplete or excess training rows",
    )
    if identity["stage"] == "I1":
        check(
            len(set(prompt_order)) == len(prompt_order), "repeated I1 training prompt"
        )
        if not identity["synthetic"]:
            check(
                digest(prompt_order) == PROMPT_ORDER[identity["seed"]],
                "wrong seeded training order",
            )
    return dict(
        steps=steps,
        seconds_per_step=mean(times),
        step_seconds=sum(times),
        reward_sum=hits,
        reward_count=steps * 64,
        mixed_groups=fraction(sum(active), steps * 8),
        initial_policy=fraction(sum(active[:k]), k * 8),
        subsequent_policies=fraction(sum(active[k:]), (steps - k) * 8),
    ), prompt_order


def checkpoint(term, step):
    prefix = f"checkpoint-{step}/"
    files = {
        name[len(prefix) :]: value
        for name, value in term["files"].items()
        if name.startswith(prefix)
    }
    check(
        {"adapter_config.json", "adapter_model.safetensors", "checkpoint.json"}
        <= files.keys(),
        "missing checkpoint inventory",
    )
    return digest(files), digest(
        {k: files[k] for k in ("adapter_config.json", "adapter_model.safetensors")}
    )


def journal(path, run, execution, term):
    """Recompute the writer's chain from original lines, using archived checkpoint digests."""
    folder = path.parents[1] / "evidence" / "runs" / path.name
    registration = read(folder / "registration.json")
    process = read(folder / "process.json")
    start = read(folder / "start.json")
    attempt = run["attempt_id"]
    match(registration, dict(attempt_id=attempt, cell_id=digest(registration["cell"])))
    match(run, dict(registration["cell"], cell_id=registration["cell_id"]))
    match(process, dict(attempt_id=attempt))
    check(
        len(list(folder.glob("step-*.json"))) == run["steps"],
        "missing or extra journal steps",
    )
    match(
        start,
        dict(
            registration_id=digest(registration),
            run_sha256=file_hash(path / "run.json"),
            process=process,
        ),
    )
    match(
        start["initial"],
        dict(
            step=0,
            cursor=0,
            optimizer_entries=0,
            scheduler_epoch=0,
            resume=None,
            model_id=run["model_id"],
        ),
    )
    events = list(lines(path / "events.jsonl"))
    first = dict(
        {k: v for k, v in execution.items() if k != "ended_ns"}, status="incomplete"
    )
    check(
        digest(events) == digest([first, execution]),
        "resume or inconsistent execution events",
    )
    head = digest(start)
    with (
        (path / "metrics.jsonl").open("rb") as metrics,
        (path / "reward_samples.jsonl").open("rb") as rewards,
    ):
        for t, raw in enumerate(metrics, 1):
            batch = b"".join(rewards.readline() for _ in range(64))
            checksum = None
            if t % 8 == 0:
                checksum, adapter = checkpoint(term, t)
                if not run["synthetic"]:
                    # The lightweight export carries these JSON files even
                    # though weight and optimizer bytes remain on the producer.
                    for name in (
                        "checkpoint.json",
                        "trainer_state.json",
                        "adapter_config.json",
                    ):
                        rel = f"checkpoint-{t}/{name}"
                        check(
                            file_hash(path / rel) == term["files"][rel],
                            "checkpoint metadata changed",
                        )
                    match(
                        read(path / f"checkpoint-{t}/checkpoint.json"),
                        dict(
                            step=t,
                            attempt_id=attempt,
                            cell_id=run["cell_id"],
                            model_id=run["model_id"],
                            adapter_id=adapter,
                        ),
                    )
                    match(
                        read(path / f"checkpoint-{t}/trainer_state.json"),
                        dict(global_step=t),
                    )
            link = dict(
                attempt_id=attempt,
                previous=head,
                step=t,
                metric_sha256=sha256(raw).hexdigest(),
                reward_step=t,
                rewards_sha256=sha256(batch).hexdigest(),
                checkpoint_sha256=checksum,
            )
            check(
                link == read(folder / f"step-{t:03d}.json"),
                "broken training evidence chain",
            )
            head = digest(link)
    match(
        read(folder / "end.json"),
        dict(attempt_id=attempt, steps=run["steps"], last=head),
    )
    match(
        term,
        dict(
            verified_steps=run["steps"],
            journal_head=head,
            registration_id=digest(registration),
            first_collapse=None,
        ),
    )
