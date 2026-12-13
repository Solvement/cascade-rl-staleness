"""Check a complete independently pinned e401 register, including rejected attempts."""

from datetime import datetime, timedelta
from fractions import Fraction
import re
from time import time_ns

from . import pool
from .continuity import (
    CELL,
    attempt_id,
    cell_id,
    digest,
    project,
    regular,
    single_process,
    verify_updates,
)
from .inputs import document, records, require, sha, string
from .metrics import collapse_step
from .s1 import accounting_rows, check_allocations, file_hash


SCHEMA = "cascade-continuity-e401"
SYNTHETIC_REGISTER = "aff553a33ed43b07610fe9b50b508dd3a8b1f48164fb94d5ff4c77a4aaec5647"
SCHEDULER = {"BOOT_FAIL", "NODE_FAIL", "PREEMPTED", "TIMEOUT", "OUT_OF_MEMORY"}
DEFINITION = dict(
    rank=64,
    dtype="bf16",
    warmup=10,
    epsilon=0.2,
    loss="dapo",
    generations=8,
    batch=8,
    length=2048,
    prompt_length=1024,
    microbatch=2,
    save_steps=8,
    vllm_memory=0.30,
)


def folder(path):
    require(
        path.is_dir()
        and not path.is_symlink()
        and not getattr(path, "is_junction", lambda: False)(),
        "missing or indirect Stage-2 directory",
    )
    return path


def table(root, pin, *, snapshot=False):
    """Establish the entire inventory before interpreting any particular outcome."""
    register = document(regular(folder(root) / "register.json"))
    rows = register.get("attempts")
    require(
        sha(pin)
        and digest(register) == pin
        and register.get("schema") == SCHEMA
        and isinstance(rows, list)
        and rows,
        "wrong independent e401 register ID or schema",
    )
    pool.field_int(register, "count", len(rows))
    external = folder(root / "external")
    expected, names, nonces = {}, set(), set()
    entries = []
    jobs = {}
    for row in rows:
        info = project(row, ("cell_id", "attempt_id", "ordinal", "files"))
        cid, n = info["cell_id"], info["ordinal"]
        require(
            sha(cid)
            and type(n) is int
            and n == 1 + len(expected.setdefault(cid, []))
            and (not entries or entries[-1][1]["cell_id"] <= cid),
            "missing, reordered or repeated e401 registration",
        )
        path = folder(folder(external / cid) / f"{n:06d}")
        expected[cid].append(path.name)
        hashes = {p.name: file_hash(regular(p)) for p in path.iterdir()}
        require(
            hashes == info["files"]
            and "registration.json" in hashes
            and not any(n.startswith("duplicate-") for n in hashes),
            "e401 external inventory or file digest mismatch",
        )
        reg = document(path / "registration.json")
        cell = reg.get("cell")
        require(
            cell_id(cell) == cid == reg.get("cell_id")
            and set(cell) == set(CELL)
            and attempt_id(reg) == reg.get("attempt_id") == info["attempt_id"]
            and reg["ordinal"] == n
            and reg["nonce"] not in nonces
            and reg["run_name"].casefold() not in names,
            "changed or reused Stage-2 attempt",
        )
        nonces.add(reg["nonce"])
        names.add(reg["run_name"].casefold())
        if "job.json" in hashes:
            job = bound(path, "job.json", reg["attempt_id"]).get("job_id")
            require(
                string(job) and re.fullmatch("[1-9][0-9]*", job),
                "invalid registered job ID",
            )
            members = jobs.setdefault(job, [])
            if members:
                prior_cell, prior_path = members[0]
                require(
                    len(members) == 1 and prior_cell != cid,
                    "reused job or excessive devices",
                )
                if "process.json" in hashes and (prior_path / "process.json").exists():
                    old = document(prior_path / "process.json")
                    proc = document(path / "process.json")
                    require(
                        proc.get("partition") == "c24m170-a100-2"
                        and all(
                            proc.get(k) == old.get(k)
                            for k in (
                                "job_id",
                                "batch_id",
                                "node",
                                "partition",
                                "restarts",
                            )
                        )
                        and proc.get("device") != old.get("device")
                        and proc.get("pid") != old.get("pid")
                        and (
                            "terminal.sacct" not in hashes
                            or not (prior_path / "terminal.sacct").exists()
                            or hashes["terminal.sacct"]
                            == file_hash(prior_path / "terminal.sacct")
                        ),
                        "conflicting shared Stage-2 allocation",
                    )
            members.append((cid, path))
        if snapshot and "terminal.json" not in hashes:
            entries.append((path, reg, None))
            continue
        require(
            {"job.json", "terminal.json", "terminal.sacct"} <= hashes.keys(),
            "unresolved Stage-2 registration",
        )
        terminal = document(path / "terminal.json")
        require(
            terminal.get("attempt_id") == reg["attempt_id"]
            and terminal.get("evidence")
            == {k: v for k, v in hashes.items() if k != "terminal.json"},
            "unbound Stage-2 terminal evidence",
        )
        entries.append((path, reg, terminal))
    require(
        {p.name for p in external.iterdir()} == set(expected)
        and all(
            {p.name for p in (external / cid).iterdir()} == set(group)
            for cid, group in expected.items()
        ),
        "unregistered Stage-2 evidence",
    )
    return entries


def ns(timestamp):
    return (timestamp - datetime(1970, 1, 1)) // timedelta(microseconds=1) * 1000


def chronological(*values):
    require(
        all(type(v) is int and v > 0 for v in values)
        and list(values) == sorted(values)
        and values[-1] <= time_ns(),
        "unverified Stage-2 chronology",
    )


def bound(path, name, identity):
    obj = document(regular(path / name))
    require(obj.get("attempt_id") == identity, f"foreign Stage-2 {name}")
    return obj


def allocations(path, reg):
    job = bound(path, "job.json", reg["attempt_id"]).get("job_id")
    require(string(job) and re.fullmatch("[1-9][0-9]*", job), "invalid Stage-2 job")
    raw = (path / "terminal.sacct").read_bytes()
    parents, steps = accounting_rows(raw, job)
    require(
        parents and reg["registered_ns"] < ns(parents[0].start) + 10**9,
        "registration after Stage-2 allocation",
    )
    for a, b in zip(parents, parents[1:]):
        require(
            a.state == "REQUEUED" and a.start < b.start and a.end <= b.start,
            "invalid pre-batch Stage-2 requeue",
        )
    batches = []
    for name, row in steps:
        owners = [p for p in parents if p.contains(row)]
        require(len(owners) == 1, "ambiguous Stage-2 step")
        if name == job + ".batch":
            require(owners == [parents[-1]] and not batches, "Stage-2 batch relaunched")
            batches.append(row)
    return job, raw, parents, batches


def process_evidence(path, reg, job, parents, batches):
    identity = reg["attempt_id"]
    batch = bound(path, "batch.json", identity)
    proc = bound(path, "process.json", identity)
    require(
        batches
        and batch.get("job_id") == job
        and batch.get("batch_id") == job + ".batch"
        and string(batch.get("node"))
        and batch.get("partition") in ("c12m85-a100-1", "c24m170-a100-2")
        and digest(project(proc, batch)) == digest(batch)
        and type(proc.get("pid")) is int
        and proc["pid"] > 0
        and string(proc.get("device"))
        and re.fullmatch(r"0|[1-9][0-9]*|GPU-[0-9A-Fa-f-]+", proc["device"])
        and isinstance(proc.get("code_sha256"), dict)
        and proc["code_sha256"]
        and all(sha(v) for v in proc["code_sha256"].values()),
        "invalid Stage-2 process binding",
    )
    pool.field_int(batch, "restarts", len(parents) - 1)
    chronological(reg["registered_ns"], batch.get("batch_ns"), proc.get("process_ns"))
    require(
        ns(batches[0].start)
        <= batch["batch_ns"]
        <= proc["process_ns"]
        < ns(batches[0].end) + 10**9,
        "process outside Stage-2 batch",
    )
    log = regular(path / "job.out").read_bytes().decode("utf-8", errors="replace")
    headers = re.findall(r"(?m)^Job [^\r\n]*", log)
    require(
        len(headers) == 1
        and headers[0].startswith(f"Job {job} ")
        and f"node={batch['node']}" in headers[0].split()
        and [x for x in headers[0].split() if x.startswith("restarts=")]
        == [f"restarts={batch['restarts']}"],
        "wrong Stage-2 log or multiple launches",
    )
    return proc


def failed_event(path, run):
    """Verify immutable failed output, including evidence of hard termination."""
    files = document(regular(path / "failure-manifest.json"))
    require(
        files
        == {
            p.relative_to(run).as_posix(): file_hash(regular(p))
            for p in run.rglob("*")
            if p.is_file()
        },
        "altered failed attempt output",
    )
    for archived, original in (
        ("failure-execution.json", "execution.json"),
        ("failure-events.jsonl", "events.jsonl"),
    ):
        require(
            file_hash(regular(path / archived)) == file_hash(regular(run / original)),
            "substituted failed launch evidence",
        )
    for name in ("metrics.jsonl", "reward_samples.jsonl"):
        retained = path / ("failure-" + name)
        if name in files or retained.exists():
            require(
                retained.is_file() and file_hash(regular(retained)) == files.get(name),
                "missing or altered independent failed prefix",
            )
    event = document(run / "execution.json")
    if event.get("status") == "incomplete":
        require(
            event.get("resume", True) is None
            and "ended_ns" not in event
            and digest(list(records(run / "events.jsonl"))) == digest([event]),
            "resumed or repeated failed launch",
        )
        return event
    return single_process(run)


def attempt_files(path, run, reg, proc, terminal, *, synthetic):
    cell, identity = reg["cell"], reg["attempt_id"]
    cfg = document(regular(run / "run.json"))
    success = terminal["outcome"] == "complete"
    event = single_process(run) if success else failed_event(path, run)
    for obj in (cfg, event):
        require(
            obj.get("attempt_id") == identity
            and obj.get("cell_id") == reg["cell_id"]
            and obj.get("kind", "EXPERIMENT")
            == ("SYNTHETIC" if synthetic else "EXPERIMENT")
            and obj.get("resume") is None,
            "wrong Stage-2 execution identity",
        )
    fields = [
        k for k in CELL if k not in ("stage1_id", "steps", "save_steps") or k in cfg
    ]
    if not synthetic:
        pool.check_pool(cell["math_pool"], cfg)
        require(
            cfg.get("reference_model_id") == cell["stage1_id"]
            and cfg.get("data_sha256") == pool.POOL["pool_sha256"]
            and cfg.get("domain") == "math"
            and cfg.get("full") is False
            and digest(cfg.get("model_sha256")) == cell["stage1_id"]
            and set(proc["code_sha256"])
            == {
                "train.py",
                "train_ops.py",
                "continuity.py",
                "protocol.py",
                "v0_cleanup.py",
            }
            and event.get("schema") == "cascade-execution-v2.1"
            and all(
                event.get(k) == cfg[k]
                for k in ("stage", "k", "seed", "model_id", "data_sha256")
            ),
            "incomplete production training definition",
        )
    require(
        digest(project(cfg, fields)) == digest(project(cell, fields))
        and cfg.get("model_id") == cell["stage1_id"]
        and event.get("steps") == cell["steps"]
        and event.get("job_id") == proc["job_id"]
        and str(event.get("adapter_root")).replace("\\", "/").split("/")[-1]
        == reg["run_name"]
        and (
            not success
            or (
                terminal.get("events_sha256")
                == file_hash(regular(run / "events.jsonl"))
                and terminal.get("execution_sha256")
                == file_hash(regular(run / "execution.json"))
            )
        ),
        "unbound Stage-2 events or run",
    )
    links = [document(p) for p in sorted(path.glob("step-*.json"))]
    require(
        {p.name for p in path.glob("step-*.json")}
        == {f"step-{i:03d}.json" for i in range(1, len(links) + 1)},
        "missing external Stage-2 step",
    )
    times = [proc["process_ns"], event.get("started_ns")]
    run_hash = file_hash(run / "run.json")
    tail = None
    if success or links or (path / "start.json").exists():
        start = document(regular(path / "start.json"))
        initial = start.get("initial")
        require(
            start.get("registration_id") == digest(reg)
            and digest(start.get("process")) == digest(proc)
            and start.get("run_sha256") == run_hash
            and isinstance(initial, dict)
            and initial.get("resume", True) is None
            and initial.get("model_id") == cell["stage1_id"]
            and all(
                sha(initial.get(f))
                for f in ("adapter", "optimizer", "policy", "scheduler", "rng")
            ),
            "invalid Stage-2 initial state or process",
        )
        for field in ("cursor", "step", "optimizer_entries", "scheduler_epoch"):
            pool.field_int(initial, field, 0)
        tail = digest(start)
        if success or links:
            tail = verify_updates(
                run, cell, identity, tail, links, complete=success, synthetic=synthetic
            )
    if not links:
        require(
            not list(run.glob("checkpoint-*"))
            and (
                not (run / "metrics.jsonl").exists()
                or (run / "metrics.jsonl").stat().st_size == 0
            ),
            "missing failure prefix",
        )
    if success or (path / "end.json").exists():
        end = bound(path, "end.json", identity)
        pool.field_int(end, "steps", cell["steps"])
        require(
            len(links) == cell["steps"]
            and tail == end.get("last")
            and (not success or tail == terminal.get("last")),
            "wrong Stage-2 chain tail",
        )
        times.append(end.get("ended_ns"))
    if event["status"] != "incomplete":
        times.append(event["ended_ns"])
    result = {}
    if success or (path / "exit.json").exists():
        result = bound(path, "exit.json", identity)
        require(
            result.get("job_id") == proc["job_id"]
            and type(result.get("returncode")) is int,
            "wrong Stage-2 exit record",
        )
        times.append(result.get("exit_ns"))
    chronological(*times)
    rewards = (
        [Fraction(int(row["reward_sum"]), 64) for row in records(run / "metrics.jsonl")]
        if links
        else []
    )
    return (
        event,
        result,
        dict(
            steps=len(links),
            last=tail,
            run_sha256=run_hash,
            collapse=collapse_step(rewards),
        ),
    )


def review_failure(path, reg, terminal, parents, batches, steps):
    review = bound(path, "review.json", reg["attempt_id"])
    pool.field_int(review, "last_step", steps)
    category = review.get("category")
    require(
        category == terminal.get("reason")
        and all(
            review.get(k) is True
            for k in (
                "balance_checked",
                "no_reusable_result",
                "queue_clear",
                "released",
                "unchanged_definition",
            )
        )
        and all(string(review.get(k)) for k in ("cause", "fix", "validation"))
        and regular(path / "review-evidence").stat().st_size > 0,
        "unresolved Stage-2 technical failure",
    )
    chronological(ns(parents[-1].end), review.get("reviewed_ns"))
    seconds = sum((p.end - p.start).total_seconds() for p in parents)
    require(
        type(review.get("allocated_seconds")) in (int, float)
        and review["allocated_seconds"] == seconds,
        "wrong Stage-2 allocation cost",
    )
    event = bound(path, "failure-execution.json", reg["attempt_id"]) if batches else {}
    state, status = parents[-1].state, event.get("status")
    if state in SCHEDULER:
        require(
            category == "scheduler"
            and review["cause"] == state
            and status in (None, "incomplete")
            and not (batches and state == "BOOT_FAIL"),
            "unconfirmed Stage-2 allocation failure",
        )
        return review
    # A generic FAILED allocation plus a free-text diagnosis cannot authorize a retry.
    require(
        category == "engineering"
        and batches
        and state == "FAILED"
        and parents[-1].exit_code != "0:0"
        and string(review.get("code_revision"))
        and string(review.get("diff"))
        and review.get("execution_sha256") == file_hash(path / "failure-execution.json")
        and review.get("diagnosis_sha256") == file_hash(path / "review-evidence"),
        "unconfirmed engineering failure",
    )
    for field, filename in (
        ("fix_sha256", "repair.diff"),
        ("validation_sha256", "validation.log"),
    ):
        artifact = regular(path / filename)
        require(
            artifact.stat().st_size and file_hash(artifact) == review.get(field),
            "unverified engineering repair",
        )
    log = regular(path / "job.out")
    require(review.get("log_sha256") == file_hash(log), "unbound failure log")
    signature = {
        "cuda_oom": ("OutOfMemoryError", b"CUDA out of memory"),
        "filesystem": ("OSError", b"Input/output error"),
        "storage_full": ("OSError", b"No space left on device"),
    }.get(review["cause"])
    if signature:
        require(
            status == "crashed"
            and event.get("error_type") == signature[0]
            and signature[1] in log.read_bytes(),
            "unverified engineering diagnosis",
        )
    else:
        require(
            review["cause"] == "teardown_abort"
            and status == "complete"
            and b"SIGABRT" in log.read_bytes(),
            "unverified teardown failure",
        )
        code = bound(path, "exit.json", reg["attempt_id"]).get("returncode")
        require(type(code) is int and code != 0, "missing teardown exit")
    return review


def phase_check(protocol, cell, pilot, synthetic):
    mode = "SYNTHETIC" if synthetic else "EXPERIMENT"
    require(
        protocol.get("kind", "EXPERIMENT") == mode
        and protocol.get("continuity") == "e401"
        and (cell["stage"] == "P1") == pilot
        and protocol.get("stage1_id") == cell["stage1_id"]
        and protocol.get("s1_source_id") == cell["s1_source_id"]
        and protocol.get("shared_lr") == cell["learning_rate"]
        and cell["beta"] == (0.05 if cell["stage"] == "I2" else 0)
        and cell["protocol_id"] == digest(protocol)
        and isinstance(protocol.get("evaluation_plan"), dict)
        and protocol["evaluation_plan"]
        and (synthetic or not protocol["evaluation_plan"].get("fixture"))
        and protocol["shared_lr"] in (5e-6, 1e-5, 2e-5)
        and digest(protocol.get("training_definition")) == digest(DEFINITION),
        "wrong e401 phase, protocol or provenance",
    )
    if pilot:
        require(
            protocol.get("phase") == "P1"
            and not {"design", "p1", "grid_pp"} & protocol.keys(),
            "P1 must be frozen independently before outcomes",
        )
    else:
        require(
            cell["stage"] in ("I1", "I2", "R")
            and (synthetic or protocol.get("design") == "balanced"),
            "unexpected Stage-2 phase",
        )
    pool.check_pool(protocol.get("math_pool"), protocol)
    definition = protocol.get("training_definition")
    fields = (
        "batch",
        "length",
        "prompt_length",
        "microbatch",
        "save_steps",
        "vllm_memory",
    )
    require(
        digest(project(definition, fields)) == digest(project(cell, fields)),
        "e401 training definition mismatch",
    )


def predecessor(history, reg):
    if history:
        prev = history[-1]
        require(
            prev["outcome"] == "technical_failure"
            and prev["terminal_id"] == reg["previous_terminal_id"]
            and prev["review"]["reviewed_ns"] < reg["registered_ns"],
            "Stage-2 redraw, lost predecessor or overlapping retry",
        )
    require(reg["ordinal"] == len(history) + 1, "multiple definitions for same cell")


def scan(root, pin, *, pilot, synthetic=False):
    """Verify one phase, retaining every technical attempt before the first result."""
    entries = table(root, pin)
    require(
        synthetic
        or (not (root / "SYNTHETIC.json").exists() and pin != SYNTHETIC_REGISTER),
        "SYNTHETIC register cannot authorize Stage-2",
    )
    protocol = document(regular(root / "protocol.json"))
    return scan_entries(root, pin, protocol, entries, pilot=pilot, synthetic=synthetic)


def scan_entries(root, pin, protocol, entries, *, pilot, synthetic=False):
    runs = folder(root / "runs")
    histories, selected = {}, {}
    for path, reg, terminal in entries:
        cell = reg["cell"]
        key = pool.key_of(cell)
        phase_check(protocol, cell, pilot, synthetic)
        require(isinstance(terminal, dict), "unresolved Stage-2 registration")
        chronological(protocol.get("frozen_at_ns"), reg["registered_ns"])
        require(reg["registered_ns"] > protocol["frozen_at_ns"], "late e401 freeze")
        history = histories.setdefault(key, [])
        predecessor(history, reg)
        run = folder(runs / reg["run_name"])
        job, raw, parents, batches = allocations(path, reg)
        final = parents[-1]
        outcome = terminal.get("outcome")
        require(
            outcome == "algorithm_outcome" or "first_collapse" not in terminal,
            "contradictory Stage-2 collapse disposition",
        )
        info = dict(
            attempt_id=reg["attempt_id"],
            ordinal=reg["ordinal"],
            job=job,
            terminal_id=digest(terminal),
            outcome=outcome,
            requeues=len(parents) - 1,
            registered_ns=reg["registered_ns"],
            allocation_end_ns=ns(final.end),
            db_index=final.index,
            steps=0,
        )
        if batches:
            proc = process_evidence(path, reg, job, parents, batches)
            event, result, updates = attempt_files(
                path, run, reg, proc, terminal, synthetic=synthetic
            )
            info.update(
                updates, device=proc["device"], pid=proc["pid"], node=proc["node"]
            )
            interval = (
                proc["process_ns"],
                result.get("exit_ns", event.get("ended_ns", event["started_ns"] + 1)),
            )
            require(
                final.contains_process(interval)
                and batches[0].contains_process(interval),
                "Stage-2 exit outside allocation",
            )
            if outcome == "complete":
                check_allocations(raw, job, len(parents) - 1, process=interval)
                require(
                    event["status"] == "complete"
                    and result["returncode"] == 0
                    and terminal.get("db_index") == final.index,
                    "invalid Stage-2 completion",
                )
            elif outcome == "technical_failure":
                require(
                    event["status"] != "nonfinite"
                    and not updates["collapse"]
                    and event.get("error_type")
                    not in ("FloatingPointError", "ArithmeticError")
                    and result.get("returncode") != 0,
                    "algorithmic or clean result cannot be retried",
                )
            else:
                require(
                    outcome == "algorithm_outcome"
                    and digest(terminal.get("first_collapse"))
                    == digest(updates["collapse"])
                    and (
                        event["status"] == "nonfinite"
                        or updates["collapse"]
                        or event.get("error_type")
                        in ("ArithmeticError", "FloatingPointError")
                    ),
                    "unresolved Stage-2 outcome",
                )
        else:
            require(
                outcome == "technical_failure"
                and not list(run.iterdir())
                and set(terminal["evidence"])
                == {
                    "registration.json",
                    "job.json",
                    "review.json",
                    "review-evidence",
                    "terminal.sacct",
                },
                "missing Stage-2 batch or concealed process",
            )
        if outcome == "technical_failure":
            review = review_failure(
                path, reg, terminal, parents, batches, info["steps"]
            )
            info["review"] = project(
                review, ("category", "cause", "allocated_seconds", "reviewed_ns")
            )
        elif outcome == "complete":
            selected[key] = reg
        history.append(info)
    grid = pool.PILOT if pilot else pool.MAIN + pool.CONTROLS
    summary = {}
    for key in grid:
        history = histories.get(key, [])
        failures = [a for a in history if a["outcome"] == "technical_failure"]
        summary[pool.name(key)] = dict(
            submissions=len(history),
            requeues=sum(a["requeues"] for a in history),
            technical_failures=len(failures),
            whole_reruns=max(0, len(history) - 1),
            selected=selected[key]["attempt_id"] if key in selected else None,
            status=history[-1]["outcome"] if history else "missing",
            attempts=history,
        )
    arms = (1, 8) if pilot else (1, 2, 4, 8)
    missing = {
        str(k): [
            s
            for st, a, s in grid
            if st in ("I1", "P1")
            and a == k
            and summary[pool.name((st, a, s))]["status"] != "complete"
        ]
        for k in arms
    }
    result = dict(
        register_id=pin,
        protocol_id=digest(protocol),
        cells=summary,
        missing_by_k=missing,
        asymmetric_missing=len({tuple(s) for s in missing.values()}) > 1,
    )
    return protocol, selected, result


def verify_synthetic(root):
    """One fixed cross-writer test, with no path to a production authorization."""
    _, selected, report = scan(root, SYNTHETIC_REGISTER, pilot=True, synthetic=True)
    marker = document(regular(root / "SYNTHETIC.json"))
    require(
        marker.get("kind") == "SYNTHETIC"
        and marker.get("register_id") == SYNTHETIC_REGISTER
        and marker.get("selected")
        == [selected[k]["attempt_id"] for k in sorted(selected)],
        "SYNTHETIC metadata disagrees with verified order",
    )
    return dict(kind="SYNTHETIC", **report)
