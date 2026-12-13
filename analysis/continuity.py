"""Independent e401 verifier. Hash files as written, never load trainer state."""

from hashlib import sha256
import json
import re

from . import pool
from .inputs import document, read_object, records, require, sha, string
from .s1 import file_hash, REQUIRED_CHECKPOINT


CELL = (
    "stage k seed protocol_id s1_source_id stage1_id math_pool steps batch "
    "microbatch learning_rate beta repeat length prompt_length vllm_memory save_steps"
).split()
ATTEMPT = "cell_id ordinal nonce run_name registered_ns previous_terminal_id".split()


def digest(obj):
    raw = json.dumps(
        obj, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    return sha256(raw).hexdigest()


def project(record, fields):
    require(
        isinstance(record, dict) and set(fields) <= record.keys(),
        "missing continuity identity fields",
    )
    return {k: record[k] for k in fields}


def cell_id(cell):
    payload = project(cell, CELL)
    key = pool.key_of(payload)
    pool.check_pool(payload["math_pool"], payload)
    for name, value in (("steps", pool.STEPS[key[0]]), ("save_steps", 8)):
        pool.field_int(payload, name, value)
    require(
        payload["repeat"] is (key[0] == "R")
        and all(sha(payload[f]) for f in ("protocol_id", "s1_source_id", "stage1_id"))
        and all(
            type(payload[f]) is int and payload[f] > 0
            for f in ("microbatch", "length", "prompt_length")
        )
        and all(
            type(payload[f]) in (int, float)
            for f in ("learning_rate", "beta", "vllm_memory")
        ),
        "bad Stage-2 cell definition",
    )
    return digest(payload)


def attempt_id(attempt):
    payload = project(attempt, ATTEMPT)
    prev = payload["previous_terminal_id"]
    require(
        sha(payload["cell_id"])
        and string(payload["nonce"])
        and re.fullmatch("[0-9a-f]{32}", payload["nonce"])
        and string(payload["run_name"])
        and payload["run_name"] not in (".", "..")
        and not re.search(r"[/\\:]", payload["run_name"])
        and all(
            type(payload[k]) is int and payload[k] > 0
            for k in ("ordinal", "registered_ns")
        )
        and (prev is None if payload["ordinal"] == 1 else sha(prev)),
        "invalid Stage-2 registration",
    )
    return digest(payload)


def single_process(directory):
    """A requeue before batch entry produces no extra trainer start."""
    events = list(records(directory / "events.jsonl"))
    require(
        all(e.get("resume", True) is None for e in events),
        "Stage-2 resume or missing fresh-start declaration",
    )
    require(
        len(events) == 2
        and events[0].get("status") == "incomplete"
        and events[1].get("status") in ("complete", "crashed", "nonfinite"),
        "expected one Stage-2 start and one terminal",
    )
    start, terminal = events
    require(
        digest(terminal) == digest(document(directory / "execution.json"))
        and digest(start)
        == digest(
            {
                **{
                    k: v
                    for k, v in terminal.items()
                    if k not in ("ended_ns", "error_type")
                },
                "status": "incomplete",
            }
        )
        and "ended_ns" not in start
        and "error_type" not in start
        and type(start.get("started_ns")) is int
        and type(terminal.get("ended_ns")) is int
        and 0 < start["started_ns"] < terminal["ended_ns"],
        "Stage-2 start and terminal disagree",
    )
    return terminal


def regular(path):
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
        f"expected dedicated evidence file {path.name}",
    )
    return path


def checkpoint_digest(directory, step, identity, cell, *, synthetic):
    folder = directory / f"checkpoint-{step}"
    require(folder.is_dir() and not folder.is_symlink(), "missing Stage-2 checkpoint")
    hashes = {p.name: file_hash(regular(p)) for p in folder.iterdir()}
    needed = REQUIRED_CHECKPOINT - ({"adapter_config.json"} if synthetic else set())
    require(needed <= hashes.keys(), "incomplete Stage-2 checkpoint")
    record = document(folder / "checkpoint.json")
    pool.field_int(record, "step", step)
    require(record.get("attempt_id") == identity, "foreign Stage-2 checkpoint")
    if synthetic:
        return digest(hashes)
    state = document(folder / "trainer_state.json")
    pool.field_int(state, "global_step", step)
    pool.field_int(state, "max_steps", cell["steps"])
    pool.field_int(state, "save_steps", 8)
    require(
        record.get("cell_id") == cell_id(cell)
        and record.get("model_id") == cell["stage1_id"]
        and record.get("adapter")
        == str(document(directory / "execution.json").get("adapter_root"))
        + f"/checkpoint-{step}"
        and record.get("adapter_id")
        == digest(
            {k: hashes[k] for k in ("adapter_config.json", "adapter_model.safetensors")}
        ),
        "wrong Stage-2 checkpoint identity",
    )
    return digest(hashes)


def byte_rows(path):
    with regular(path).open("rb") as f:
        for i, raw in enumerate(f, 1):
            require(raw.endswith(b"\n"), f"{path.name}:{i}: truncated line")
            yield raw, read_object(raw.decode("utf-8"), f"{path.name}:{i}")


def reward_block(rows, identity, first, generation, k):
    """Consume exactly 64 original lines. No prompt text leaves this verifier."""
    block = sha256()
    prompts, bits = [], []
    for i in range(64):
        item = next(rows, None)
        require(item is not None, "missing Stage-2 reward block")
        raw, row = item
        block.update(raw)
        exposure = 64 * (first - 1) + i
        for field, expected in (
            ("first_exposure_step", first),
            ("step", generation + 1),
            ("rollout", generation // k + 1),
            ("sample", exposure - generation * 64),
            ("exposure_id", exposure),
            ("group_id", exposure // 8),
        ):
            pool.field_int(row, field, expected)
        reward = row.get("reward")
        require(
            row.get("attempt_id") == identity
            and type(reward) in (float, int)
            and reward in (0, 1)
            and type(row.get("prompt_id")) is int,
            "foreign or invalid Stage-2 reward",
        )
        prompts.append(row["prompt_id"])
        bits.append(int(reward))
    active = sum(0 < sum(bits[i : i + 8]) < 8 for i in range(0, 64, 8))
    return block.hexdigest(), prompts, sum(bits), active


def verify_updates(
    directory, cell, identity, anchor, links, *, complete, synthetic=False
):
    """Compare every independently retained link. Never reconstruct a missing link."""
    require(
        sha(identity) and sha(anchor) and isinstance(links, list),
        "missing independent Stage-2 chain",
    )
    stage, k, seed = pool.key_of(cell)
    budget = pool.STEPS[stage]
    require(
        len(links) == budget if complete else len(links) <= budget,
        "wrong Stage-2 chain length",
    )
    repeat = stage == "R"
    previous = anchor
    samples = byte_rows(directory / "reward_samples.jsonl")
    metrics = byte_rows(directory / "metrics.jsonl")
    try:
        for step, link in enumerate(links, 1):
            item = next(metrics, None)
            require(item is not None, "missing Stage-2 metric")
            raw, row = item
            gen = (step - 1) // k * k
            first = gen + 1 if repeat else step
            if first == step:
                rewards, prompts, wins, active = reward_block(
                    samples, identity, first, gen, k
                )
            start = ((first - 1) // k if repeat else first - 1) * 8
            expected = pool.permutation(seed)[start : start + 8]
            for field, value in (
                ("step", step),
                ("generation_policy_step", gen),
                ("k", k),
                ("seed", seed),
                ("reward_count", 64),
                ("reuse", step - gen if repeat else 1),
                ("policy_lag", step - gen - 1),
            ):
                pool.field_int(row, field, value)
            if not synthetic or "active_groups" in row:
                pool.field_int(row, "active_groups", active)
            pool.field_int(row, "rollout", gen // k + 1)
            require(
                row.get("attempt_id") == identity
                and row.get("stage") == stage
                and row.get("finite") is True
                and row.get("model_id", cell["stage1_id"] if synthetic else None)
                == cell["stage1_id"]
                and row.get("repeat", repeat if synthetic else None) is repeat
                and type(row.get("reward_sum")) in (int, float)
                and row["reward_sum"] == wins
                and prompts == [p for p in expected for _ in range(8)]
                and digest(
                    pool.group_fields(dict(row, repeat=repeat)).get("prompt_ids")
                )
                == digest(expected),
                f"foreign Stage-2 update or reward mismatch at {step}",
            )
            checkpoint = (
                checkpoint_digest(directory, step, identity, cell, synthetic=synthetic)
                if step % 8 == 0
                else None
            )
            record = dict(
                attempt_id=identity,
                step=step,
                previous=previous,
                metric_sha256=sha256(raw).hexdigest(),
                reward_step=first,
                rewards_sha256=rewards,
                checkpoint_sha256=checkpoint,
            )
            require(digest(link) == digest(record), f"Stage-2 chain mismatch at {step}")
            previous = digest(record)
        require(next(metrics, None) is None, "unbound Stage-2 metrics")
        if complete:
            require(next(samples, None) is None, "unbound Stage-2 rewards")
    finally:
        samples.close()
        metrics.close()
    require(
        {p.name for p in directory.glob("checkpoint-*")}
        == {f"checkpoint-{i}" for i in range(8, len(links) + 1, 8)},
        "unbound Stage-2 checkpoint",
    )
    return previous


def historical(obj):
    rows = obj.get("runs", [])
    require(isinstance(rows, list), "invalid historical runs")
    for row in (obj, obj.get("stage2_protocol", {}), *rows):
        require(
            isinstance(row, dict)
            and not {"attempt_id", "cell_id", "continuity", "p1_evidence"} & row.keys(),
            "cannot downgrade e401 evidence to historical replay",
        )


def replay(obj, files, *, report=False):
    """Source files are supplied independently, never taken from the submitted JSON."""
    from .e0 import convert
    from .records import _bind_attempts, _read_with_pool
    from .report import _summarize

    require(
        files
        and not files.archive
        and files.manifest
        and files.ledger
        and isinstance(obj.get("continuity"), dict),
        "missing external e401 evidence or original Stage-2 manifest",
    )
    original = convert(files.manifest, s1_files=files)
    require(
        original["kind"] == "EXPERIMENT" and original["schema"] == pool.EXPORT,
        "expected current formal Stage-2 export",
    )
    if report:
        parsed, audit = _read_with_pool(original, s1_files=files)
        _bind_attempts(original, parsed)
        original = _summarize(original, parsed, audit)
    require(
        digest(obj) == digest(original),
        "e401 replay differs from submitted observations",
    )


def independent(files, path):
    from .snapshots import read_snapshots

    root, pin = files.ledger, files.head
    require(
        root and pin and files.pilot and not files.archive,
        "missing independent e401 archive, e409 head or pilot freeze",
    )
    outside = [path.parent, files.candidate, files.run]
    require(
        all(not root.resolve().is_relative_to(r.resolve()) for r in outside)
        and all(
            not pin.resolve().is_relative_to(r.resolve()) for r in (*outside, root)
        ),
        "expected external Stage-2 snapshot head and archive",
    )
    raw = regular(pin).read_bytes()
    require(
        re.fullmatch(rb"[0-9a-f]{64}(?:\r?\n)?", raw), "invalid Stage-2 snapshot pin"
    )
    archive, entries = read_snapshots(root, raw.strip().decode("ascii"))
    pilot = document(regular(files.pilot))
    require(
        pilot.get("phase") == "P1"
        and pilot.get("continuity") == "e401"
        and pilot.get("kind", "EXPERIMENT") == "EXPERIMENT"
        and not (root / "SYNTHETIC.json").exists(),
        "invalid or synthetic P1 freeze",
    )
    return archive, entries, pilot


def phase(root, archive, entries, protocol, *, pilot):
    from .ledger import scan_entries

    subset = [
        entry
        for entry in entries
        if entry[1]["cell"]["stage"] != "G0"
        and (entry[1]["cell"]["stage"] == "P1") == pilot
    ]
    require(subset, "no registered Stage-2 attempts")
    return scan_entries(
        root, next(reversed(archive.sequence)), protocol, subset, pilot=pilot
    )


def pilot_audit(path, files):
    from .formal import check_merge
    from .design import validate_merge

    merge = document(path)
    check_merge(merge, s1_files=files, roots=(path.parent,))
    archive, entries, protocol = independent(files, path)
    _, _, result = phase(files.ledger, archive, entries, protocol, pilot=True)
    validate_merge(merge, protocol["stage1_id"])
    require(protocol["s1_source_id"] == merge["s1_source_id"], "wrong P1 source")
    return dict(kind="P1_CONTINUITY_ONLY", head=archive.head, **result)


def verify(path, spec, out, files):
    """Match all selected attempts, including P1, to raw inputs before export."""
    from .formal import SELECTION
    from .ledger import SCHEMA
    from .snapshots import pilot_evidence

    archive, entries, pilot = independent(files, path)
    _, earlier, first = phase(files.ledger, archive, entries, pilot, pilot=True)
    main, selected, later = phase(
        files.ledger, archive, entries, out["stage2_protocol"], pilot=False
    )
    require(
        set(earlier) == set(pool.PILOT)
        and first["protocol_id"] != later["protocol_id"] == out["protocol_id"]
        and digest(out["stage2_protocol"]) == later["protocol_id"]
        and pilot["stage1_id"] == main["stage1_id"] == out["s1_id"]
        and pilot["s1_source_id"]
        == main["s1_source_id"]
        == out["merge"]["s1_source_id"]
        and pilot["shared_lr"] == main["shared_lr"],
        "incompatible e401 freezes",
    )
    for result in first["cells"].values():
        final = result["attempts"][-1]
        require(
            final["outcome"] == "complete"
            and final["collapse"] is None
            and final["allocation_end_ns"] < main["frozen_at_ns"],
            "P1 unresolved, collapsed or later than main freeze",
        )
    pilot_evidence(path, spec, files.ledger, archive, main, first, earlier, out)
    archive.precedes_main(first["register_id"], entries)
    history = out.get("pool_history", {}).get("runs", [])
    indexed = {pool.key_of(row): row for row in history if row.get("stage") != "G0"}
    require(
        set(indexed) == set(earlier) | set(selected),
        "missing or unselected e401 pool history",
    )
    for key, row in indexed.items():
        group = first if key in earlier else later
        chosen = group["cells"][pool.name(key)]["attempts"][-1]
        require(
            row.get("protocol_id") == group["protocol_id"]
            and row.get("job") == chosen["job"]
            and row.get("run_sha256") == chosen["run_sha256"]
            and row.get("steps") == chosen["steps"]
            and row.get("complete") is (chosen["outcome"] == "complete"),
            "e401 attempt differs from pool history",
        )
    require(
        set(selected) == {pool.key_of(row) for row in out["runs"]},
        "e401 registration omitted or substituted",
    )
    require(
        not any(
            name in out["s1"].get(field, {})
            for name in SELECTION
            for field in ("eval_evidence", "kl_evidence")
        ),
        "unexpected Stage-2 identity on S1",
    )
    for item, row in zip(spec["runs"], out["runs"], strict=True):
        key = pool.key_of(row)
        reg = selected[key]
        run = files.ledger / "runs" / reg["run_name"]
        require(
            (path.parent / item["training"]).resolve() == run.resolve()
            and row["execution"]["attempt_id"] == reg["attempt_id"]
            and row["execution"]["cell_id"] == reg["cell_id"],
            "wrong selected Stage-2 directory or attempt",
        )
        terminal_id = later["cells"][pool.name(key)]["attempts"][-1]["terminal_id"]
        for point in row["evals"]:
            for name in ("eval_evidence", "kl_evidence"):
                if name in point:
                    archive.bind(point[name], reg, terminal_id)
        row.update(
            attempt_id=reg["attempt_id"],
            cell_id=reg["cell_id"],
            terminal_id=terminal_id,
        )
    return dict(schema=SCHEMA, head=archive.head, pilot=first, main=later)
