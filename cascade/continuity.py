"""e401. A separate append-only evidence tree for one uninterrupted Stage-2 process.

No scheduling or retraining here. A missing or ambiguous record blocks the cell.
The independent consumer must retain its own copy of the observed ledger.
"""
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
from time import time_ns

from cascade.provenance import file_sha256

FIELDS = ("stage", "k", "seed", "protocol_id", "s1_source_id", "stage1_id", "math_pool",
          "steps", "batch", "microbatch", "learning_rate", "beta", "repeat", "length",
          "prompt_length", "vllm_memory", "save_steps")
REG = ("cell_id", "ordinal", "nonce", "run_name", "registered_ns", "previous_terminal_id")
ROOT = Path("evidence/stage2")
DEFINITION = dict(rank=64, dtype="bf16", warmup=10, epsilon=.2, loss="dapo", generations=8,
                  batch=8, length=2048, prompt_length=1024, microbatch=2, save_steps=8, vllm_memory=.30)


def continuous(args):
    return args.stage in ("P1", "I1", "I2", "R") or (args.stage == "G0" and args.domain == "math")


def check(condition, reason):
    if not condition:
        raise ValueError("Stage-2 continuity: " + reason)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def identity(obj):
    return digest(canonical(obj))


def read(path):
    check(path.is_file() and not path.is_symlink(), "missing or indirect "+path.name)
    return json.loads(path.read_bytes())


def publish(path, obj):
    # Never replace a link, even after a partial write or process failure.
    with path.open("xb") as out:
        out.write(canonical(obj)+b"\n")
        out.flush()
        os.fsync(out.fileno())
    return identity(obj)


def cell(args, protocol):
    from cascade.math_pool import descriptor
    check(not args.resume and protocol["frozen_at_ns"] < time_ns()
          and type(protocol["frozen_at_ns"]) is int and protocol["frozen_at_ns"] > 0,
          "resume or missing pre-run freeze")
    check(protocol["math_pool"] == descriptor() and identity(protocol) == args.protocol_id
          and protocol["stage1_id"] == args.stage1_id, "configuration identity")
    check(protocol["s1_source_id"] == os.environ["CASCADE_S1_SOURCE_ID"]
          and protocol.get("kind", "EXPERIMENT") == "EXPERIMENT" and protocol["batch"] == args.batch == 8
          and protocol["shared_lr"] == args.learning_rate and protocol.get("evaluation_plan")
          and protocol.get("training_definition") and protocol.get("continuity") == "e401",
          "unfrozen research conditions")
    check(identity(protocol["training_definition"]) == identity(DEFINITION)
          and all(getattr(args, k) == DEFINITION[k] for k in DEFINITION if k in FIELDS),
          "changed training definition")
    if args.stage in ("G0", "P1"):
        check(protocol.get("phase") == args.stage and "p1" not in protocol and "grid_pp" not in protocol
              and "design" not in protocol, "G0/P1 require their own pilot configuration")
    else:
        check(protocol.get("design") == "balanced", "downstream freeze")
    return {k: protocol[k] if k in ("math_pool", "s1_source_id") else getattr(args, k) for k in FIELDS}


def history(root, cell_id):
    parent = root/cell_id
    entries = sorted(parent.iterdir()) if parent.exists() else []
    prior, reviewed = None, 0
    for i, path in enumerate(entries, 1):
        check(path.name == f"{i:06d}" and not path.is_symlink(), "attempt sequence")
        reg = read(path/"registration.json")
        check(reg["previous_terminal_id"] == prior and reg["registered_ns"] > reviewed
              and reg["ordinal"] == i and reg["cell_id"] == cell_id
              and identity(reg["cell"]) == cell_id and reg["attempt_id"] == identity({k: reg[k] for k in REG}),
              "broken registration")
        if not (path/"terminal.json").exists():
            check(i == len(entries), "unsettled predecessor")
            return entries, None
        terminal = read(path/"terminal.json")
        check(terminal["attempt_id"] == reg["attempt_id"], "wrong terminal")
        if terminal["outcome"] != "complete":
            check(terminal == failure_record(path, read(path/"review.json")), "failed history changed")
        if terminal["outcome"] != "technical_failure":
            check(i == len(entries), "selection after a settled result")
            return entries, terminal
        prior = identity(terminal)
        reviewed = read(path/"review.json")["reviewed_ns"]
    return entries, prior


def register(config, run, root=ROOT):
    check(not run.exists() and not run.is_symlink() and not root.resolve().is_relative_to(run.resolve())
          and set(config) == set(FIELDS), "fresh output and independent evidence required")
    key = identity(config)
    paths, previous = history(root, key)
    check(not paths or isinstance(previous, str), "active or already selected cell")
    check(all(read(p/"registration.json")["run_name"] != run.name for p in paths), "reused attempt name")
    now = time_ns()
    check(not paths or now > read(paths[-1]/"review.json")["reviewed_ns"], "retry before review")
    ordinal = len(paths)+1
    path = root/key/f"{ordinal:06d}"
    path.mkdir(parents=True, exist_ok=False)
    run.mkdir(exist_ok=False)
    data = dict(cell_id=key, ordinal=ordinal, nonce=secrets.token_hex(16), run_name=run.name,
                registered_ns=now, previous_terminal_id=previous)
    publish(path/"registration.json", dict(data, cell=config, attempt_id=identity(data)))
    return path


def bind(path, job):
    check(re.fullmatch("[1-9][0-9]*", job), "job id")
    info = read(path/"registration.json")
    publish(path/"job.json", dict(attempt_id=info["attempt_id"], job_id=job))


def batch(path, env):
    # A scheduler may start the batch before the receipt returns to the submitter.
    # Preserve both independent observations. Never overwrite an earlier batch.
    info = read(path/"registration.json")
    job = env["SLURM_JOB_ID"]
    check(re.fullmatch("[1-9][0-9]*", job) and env["SLURM_JOB_NAME"] == info["run_name"]
          and env["SLURM_JOB_ACCOUNT"] == "cs_gy_6923-2026fa"
          and env["SLURM_JOB_PARTITION"] in ("c12m85-a100-1", "c24m170-a100-2"),
          "scheduler allocation")
    event = dict(attempt_id=info["attempt_id"], job_id=job, batch_id=job+".batch",
                 node=env["SLURMD_NODENAME"], restarts=int(env.get("SLURM_RESTART_COUNT", "0")),
                 partition=env["SLURM_JOB_PARTITION"], batch_ns=time_ns())
    check(event["restarts"] >= 0 and event["node"], "batch identity")
    if (path/"batch.json").exists():
        publish(path/f"duplicate-batch-{time_ns()}.json", event)
        raise ValueError("Stage-2 batch already entered")
    publish(path/"batch.json", event)


def require_binding(path, reg):
    allocation = read(path/"batch.json")
    receipt = read(path/"job.json")
    check(receipt == dict(attempt_id=reg["attempt_id"], job_id=allocation["job_id"])
          and allocation["attempt_id"] == reg["attempt_id"] and allocation["batch_id"] == receipt["job_id"]+".batch",
          "submission or allocation changed")
    return allocation


def enter(config, run, env=os.environ, root=ROOT):
    path = Path(env["CASCADE_ATTEMPT"])
    paths, previous = history(root, identity(config))
    if paths and path.resolve() == paths[-1].resolve() and (path/"process.json").exists():
        if previous is None:
            publish(path/f"duplicate-process-{time_ns()}.json", dict(pid=os.getpid(), job_id=env["SLURM_JOB_ID"]))
        raise ValueError("Stage-2 process already entered")
    check(previous is None and paths and path.resolve() == paths[-1].resolve()
          and not run.is_symlink() and run.is_dir() and not any(run.iterdir())
          and run.resolve().parent == Path("runs").resolve(), "single registered empty output")
    reg = read(path/"registration.json")
    allocation = require_binding(path, reg)
    device = env["CUDA_VISIBLE_DEVICES"]
    check(reg["run_name"] == run.name == env["SLURM_JOB_NAME"] and allocation["job_id"] == env["SLURM_JOB_ID"]
          and allocation["node"] == env["SLURMD_NODENAME"] and allocation["partition"] == env["SLURM_JOB_PARTITION"]
          and allocation["restarts"] == int(env.get("SLURM_RESTART_COUNT", "0"))
          and re.fullmatch(r"[0-9]+|GPU-[0-9A-Fa-f-]+", device), "process identity")
    process = dict(**allocation, device=device, pid=os.getpid(), process_ns=time_ns(),
                   code_sha256={n: file_sha256(Path("cascade")/n) for n in
                                ("train.py", "train_ops.py", "continuity.py", "protocol.py", "v0_cleanup.py")})
    publish(path/"process.json", process)
    return Journal(path, run, reg, process)


def initial_state(trainer):
    import random
    import torch
    import numpy as np
    from hpc.resume_probe import state_hash
    trainable = {k: p for k, p in trainer.model.named_parameters() if p.requires_grad}
    b = [p for k, p in trainable.items() if ".lora_B." in k]
    check(b and all(not p.detach().count_nonzero().item() for p in b)
          and all(".lora_" in k for k in trainable)
          and trainer.lr_scheduler.last_epoch == 0 and trainer._buffered_inputs is None,
          "new LoRA and schedule required")
    rng = dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
               cuda=torch.cuda.get_rng_state_all())
    return dict(step=trainer.state.global_step, cursor=trainer._step, resume=None,
                optimizer_entries=len(trainer.optimizer.state), model_id=trainer.run_spec["model_id"],
                scheduler_epoch=trainer.lr_scheduler.last_epoch,
                optimizer=state_hash(trainer.optimizer.state_dict()),
                scheduler=state_hash(trainer.lr_scheduler.state_dict()), rng=state_hash(rng),
                policy=state_hash(trainer.model.state_dict()), adapter=state_hash(trainable))


def checkpoint_hash(path, attempt, step):
    c = read(path/"checkpoint.json")
    check(c["attempt_id"] == attempt and c["step"] == step, "foreign checkpoint")
    files = list(path.iterdir())
    check(not path.is_symlink() and all(f.is_file() and not f.is_symlink() for f in files)
          and {"checkpoint.json", "adapter_model.safetensors", "cascade_rollout.pt", "optimizer.pt",
               "trainer_state.json", "scheduler.pt", "rng_state.pth"} <= {f.name for f in files},
          "incomplete checkpoint")
    return identity({f.name: file_sha256(f) for f in files})


def link(attempt, previous, step, metric, rewards, checkpoint, repeat):
    row = json.loads(metric)
    first = step-(step-1)%8 if repeat else step
    check(row["attempt_id"] == attempt and row["step"] == step and len(rewards) == 64
          and metric.endswith(b"\n") and row["finite"] is True and (checkpoint is not None) == (step%8 == 0),
          "foreign metric, invalid step or missing evidence")
    for offset, line in enumerate(rewards):
        s = json.loads(line)
        check(line.endswith(b"\n") and s["attempt_id"] == attempt and s["first_exposure_step"] == first
              and s["exposure_id"] == (first-1)*64+offset, "foreign or reordered rewards")
    return dict(attempt_id=attempt, previous=previous, step=step, metric_sha256=digest(metric),
                reward_step=first, rewards_sha256=digest(b"".join(rewards)), checkpoint_sha256=checkpoint)


class Journal:
    def __init__(self, path, run, reg, process):
        self.path, self.run, self.reg, self.process = path, run, reg, process
        self.attempt = reg["attempt_id"]
        self.step = 0
        self.pending = None
        self.previous = None
        self.reward_cursor = 0

    def begin(self, initial):
        check(self.previous is None and initial["optimizer_entries"] == initial["step"] == initial["cursor"] == 0
              and initial["resume"] is None and initial["model_id"] == self.reg["cell"]["stage1_id"],
              "loaded or wrong initial state")
        start = dict(process=self.process, registration_id=identity(self.reg), initial=initial,
                     run_sha256=file_sha256(self.run/"run.json"))
        self.previous = publish(self.path/"start.json", start)

    def metric(self, step, raw):
        check(self.previous and self.pending is None and step == self.step+1, "nonconsecutive metrics")
        if not self.reg["cell"]["repeat"] or (step-1)%8 == 0:
            with (self.run/"reward_samples.jsonl").open("rb") as source:
                source.seek(self.reward_cursor)
                self.rewards = [source.readline() for _ in range(64)]
                self.reward_cursor = source.tell()
        self.pending = raw
        if step % 8:
            self.seal(step)

    def seal(self, step):
        check(self.pending and step == self.step+1, "unexpected checkpoint or missing metric")
        manifest = checkpoint_hash(self.run/f"checkpoint-{step}", self.attempt, step) if step%8 == 0 else None
        x = link(self.attempt, self.previous, step, self.pending, self.rewards, manifest, self.reg["cell"]["repeat"])
        self.previous = publish(self.path/f"step-{step:03}.json", x)
        self.step, self.pending = step, None

    def finish(self):
        check(self.step == self.reg["cell"]["steps"] and not self.pending, "incomplete steps")
        publish(self.path/"end.json", dict(attempt_id=self.attempt, steps=self.step, last=self.previous,
                                            ended_ns=time_ns()))


def manifest(path):
    names = [f for f in path.iterdir() if f.name != "terminal.json"]
    check(all(f.is_file() and not f.is_symlink() for f in names), "unexpected ledger entry")
    return {f.name: file_sha256(f) for f in names}


def verify_steps(path, run):
    """Recompute from original bytes and compare every separately recorded link."""
    from hpc.summarize import audit
    reg = read(path/"registration.json")
    attempt, config = reg["attempt_id"], reg["cell"]
    process = read(path/"process.json")
    batch_info = require_binding(path, reg)
    check(all(process[k] == v for k, v in batch_info.items())
          and process["pid"] > 0 and process["device"] and process["code_sha256"], "wrong process")
    start = read(path/"start.json")
    initial = start["initial"]
    spec = read(run/"run.json")
    check(start["process"] == process and start["registration_id"] == identity(reg)
          and start["run_sha256"] == file_sha256(run/"run.json")
          and spec["cell_id"] == reg["cell_id"] and spec["attempt_id"] == attempt
          and spec["model_id"] == initial["model_id"] == config["stage1_id"]
          and initial["resume"] is None and initial["optimizer_entries"] == initial["cursor"]
          == initial["step"] == initial["scheduler_epoch"] == 0
          and all(re.fullmatch("[a-f0-9]{64}", initial[k])
                  for k in ("optimizer", "scheduler", "rng", "policy", "adapter"))
          and all(spec[k] == config[k] for k in FIELDS if k not in ("stage1_id", "save_steps", "steps")),
          "start, model or run mismatch")
    metrics = (run/"metrics.jsonl").read_bytes().splitlines(keepends=True)
    rewards = (run/"reward_samples.jsonl").read_bytes().splitlines(keepends=True)
    n = config["steps"]
    check(len(metrics) == n and len(rewards) == n*64//(8 if config["repeat"] else 1)
          and {p.name for p in run.glob("checkpoint-*")} == {f"checkpoint-{i}" for i in range(8, n+1, 8)}
          and len(list(path.glob("step-*.json"))) == n, "incomplete or surplus rows")
    previous = identity(start)
    for i, line in enumerate(metrics, 1):
        offset = (i-1)//(8 if config["repeat"] else 1)*64
        checkpoint = checkpoint_hash(run/f"checkpoint-{i}", attempt, i) if i%8 == 0 else None
        record = link(attempt, previous, i, line, rewards[offset:offset+64], checkpoint, config["repeat"])
        check(record == read(path/f"step-{i:03}.json"), f"step {i} independently recorded bytes differ")
        previous = identity(record)
    end = read(path/"end.json")
    check(end["attempt_id"] == attempt and end["last"] == previous and end["steps"] == n,
          "wrong chain endpoint")
    rows = list(map(json.loads, metrics))
    samples = list(map(json.loads, rewards))
    order, _ = audit(rows, config["k"], repeat=config["repeat"], batch=8, lr=config["learning_rate"],
                     samples=samples)
    from cascade.math_pool import order as stream, prompts
    ids = stream(config["seed"])
    check(order == [x for step in range(n) for x in prompts(ids, step, repeat=config["repeat"])],
          "prompt order or wave boundary")
    check(all(r["generation_policy_step"] == i-i%config["k"] and r["policy_lag"] == i%config["k"]
              and r["k"] == config["k"] and r["seed"] == config["seed"]
              and r["stage"] == config["stage"] for i, r in enumerate(rows)), "wrong rollout identity")
    for index, sample in enumerate(samples):
        wave, local = divmod(index, 64 if config["repeat"] else 64*config["k"])
        check(sample["rollout"] == wave+1 and sample["step"] == wave*config["k"]+1
              and sample["sample"] == local, "generation agreement")
    return previous


def successful_record(path, run):
    from cascade.s1_source import terminal
    reg = read(path/"registration.json")
    check(run.name == reg["run_name"] and not run.is_symlink()
          and not list(path.glob("duplicate-*")), "renamed output or repeated entry")
    allocation = require_binding(path, reg)
    process = read(path/"process.json")
    job = allocation["job_id"]
    event = read(run/"execution.json")
    events = list(map(json.loads, (run/"events.jsonl").read_bytes().splitlines()))
    exit_row = read(path/"exit.json")
    check(len(events) == 2 and events[1] == event and event["status"] == "complete"
          and events[0] == dict({k: v for k, v in event.items() if k != "ended_ns"}, status="incomplete")
          and event["resume"] is None and event["attempt_id"] == reg["attempt_id"] == exit_row["attempt_id"]
          and event["job_id"] == job == exit_row["job_id"] and exit_row["returncode"] == 0
          and event["steps"] == reg["cell"]["steps"] and event["cell_id"] == reg["cell_id"]
          and event["adapter_root"] == (run.name if event.get("kind") == "SYNTHETIC" else str(run.resolve()))
          and reg["registered_ns"] <= allocation["batch_ns"] <= process["process_ns"] <= event["started_ns"]
          <= read(path/"end.json")["ended_ns"] <= event["ended_ns"] <= exit_row["exit_ns"],
          "resume, restart or unclean exit")
    raw = (path/"terminal.sacct").read_text()
    terminal(raw, job, process["process_ns"], exit_row["exit_ns"], allocation["restarts"])
    parent = [line.split("|")[1] for line in raw.splitlines() if line.startswith(job+"|")
              and line.split("|")[2] == "COMPLETED"]
    log = (path/"job.out").read_bytes()
    heads = [s for s in log.splitlines() if s.startswith(f"Job {job} ".encode())]
    check(len(parent) == len(heads) == 1 and f" restarts={allocation['restarts']} ".encode() in heads[0],
          "batch restart or incomplete original log")
    return dict(attempt_id=reg["attempt_id"], outcome="complete", db_index=parent[0],
                last=verify_steps(path, run), events_sha256=file_sha256(run/"events.jsonl"),
                execution_sha256=file_sha256(run/"execution.json"), evidence=manifest(path))


def failure_prefix(path, reg, last):
    """Verify consumed bytes independently of any human explanation or later scheduler failure."""
    from cascade.pilot_evidence import first_collapse
    from cascade.math_pool import order, prompts
    start = read(path/"start.json")
    process = read(path/"process.json")
    cell, attempt = reg["cell"], reg["attempt_id"]
    check(start["process"] == process and start["registration_id"] == identity(reg)
          and process["attempt_id"] == attempt and start["initial"]["resume"] is None
          and 0 <= last <= cell["steps"], "failed process mismatch")
    files = read(path/"failure-manifest.json")
    event = read(path/"failure-execution.json")
    events = (path/"failure-events.jsonl").read_bytes()
    records = list(map(json.loads, events.splitlines()))
    check(files["events.jsonl"] == digest(events)
          and files["execution.json"] == file_sha256(path/"failure-execution.json")
          and files["run.json"] == start["run_sha256"] and records[-1] == event
          and records[0]["status"] == "incomplete" and len(records) == (1 if event["status"] == "incomplete" else 2)
          and all(e["attempt_id"] == attempt and e["resume"] is None for e in records), "failed event history")
    def retained(name):
        if name not in files and not last and not (path/("failure-"+name)).exists():
            return []
        raw = (path/("failure-"+name)).read_bytes()
        check(files[name] == digest(raw), "failed raw data changed")
        return raw.splitlines(keepends=True)
    metrics, responses = retained("metrics.jsonl"), retained("reward_samples.jsonl")
    check(len(metrics) == last, "unsealed or missing failed step")
    ids, previous = order(cell["seed"]), identity(start)
    rows = []
    for i, line in enumerate(metrics, 1):
        saved = read(path/f"step-{i:03}.json")
        offset = (i-1)//(8 if cell["repeat"] else 1)*64
        rewards = responses[offset:offset+64]
        checkpoint = None
        if i%8 == 0:
            prefix = f"checkpoint-{i}/"
            hashes = {k[len(prefix):]: v for k, v in files.items() if k.startswith(prefix)}
            check(hashes, "missing checkpoint evidence")
            checkpoint = identity(hashes)
        check(link(attempt, previous, i, line, rewards, checkpoint, cell["repeat"]) == saved,
              "failed step chain changed")
        previous = identity(saved)
        row = json.loads(line)
        actual = list(map(json.loads, rewards))
        total = 0
        for j, pid in enumerate(prompts(ids, i-1, repeat=cell["repeat"])):
            group = row["groups"][j]
            group_id = offset//8+j
            check(group["prompt_id"] == pid and group["group_id"] == group_id
                  and group["exposure_ids"] == list(range(group_id*8, group_id*8+8)), "wrong failed group")
            for sample in actual[j*8:j*8+8]:
                check(sample["prompt_id"] == pid and sample["group_id"] == group_id
                      and type(sample["reward"]) in (float, int) and sample["reward"] in (0, 1), "failed reward")
                total += sample["reward"]
        check(len(row["groups"]) == 8 and row["reward_sum"] == total and row["reward"] == total/64,
              "wrong failed numerator")
        rows.append(row)
    return first_collapse(rows)


def failure_record(path, review):
    """No classifier infers a technical failure from a low score or an exit code."""
    reg = read(path/"registration.json")
    receipt = read(path/"job.json")
    job = receipt["job_id"]
    raw = [s.split("|") for s in (path/"terminal.sacct").read_text().splitlines()]
    parents = sorted([s for s in raw if s[0] == job], key=lambda r: r[4])
    batches = [s for s in raw if s[0] == job+".batch"]
    failed = {"NODE_FAIL", "PREEMPTED", "TIMEOUT", "FAILED", "OUT_OF_MEMORY", "CANCELLED", "BOOT_FAIL"}
    check(receipt["attempt_id"] == reg["attempt_id"] == review["attempt_id"] and parents and len(batches) <= 1
          and len({s[1] for s in parents}) == len(parents)
          and all(len(s) == 6 and s[0] in {job, job+".batch", job+".extern"}
                  and s[2] in failed | {"REQUEUED", "COMPLETED"} and s[5] not in ("Unknown", "") for s in raw)
          and all(r[2] == "REQUEUED" for r in parents[:-1]) and parents[-1][2] in failed
          and all((not s[1] or s[1] == parents[-1][1]) and s[2] in failed|{"COMPLETED"} for s in batches),
          "unresolved or ambiguous technical failure")
    def stamp(t):
        return int(datetime.strptime(t, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
    spans = [(stamp(r[4]), stamp(r[5])) for r in parents]
    check(all(a <= b for a, b in spans) and all(p[1] <= q[0] for p, q in zip(spans, spans[1:]))
          and all(p[1].isdigit() for p in parents) and
          all(spans[-1][0] <= stamp(r[4]) <= spans[-1][1]
              and stamp(r[4]) <= stamp(r[5]) <= spans[-1][1]+2 for r in batches),
          "contradictory allocations")
    check(review["category"] in ("scheduler", "hardware", "engineering", "algorithm", "unknown")
          and review["cause"].strip() and type(review["reviewed_ns"]) is int and review["reviewed_ns"] <= time_ns()
          and 0 < reg["registered_ns"] < (spans[0][0]+1)*10**9 and review["reviewed_ns"] >= spans[-1][1]*10**9
          and type(review["last_step"]) is int and review["last_step"] == len(list(path.glob("step-*.json")))
          and type(review["allocated_seconds"]) in (float, int)
          and review["allocated_seconds"] == sum(b-a for a, b in spans)
          and (path/"review-evidence").stat().st_size > 0,
          "unreviewed or nontechnical failure")
    if (path/"batch.json").exists():
        allocation = require_binding(path, reg)
        check(len(batches) == 1 and allocation["restarts"] == len(parents)-1
              and (path/"job.out").is_file(), "missing failed batch")
    event = {}
    if (path/"process.json").exists():
        event = read(path/"failure-execution.json")
        check(event["attempt_id"] == reg["attempt_id"] and event["job_id"] == job
              and event.get("resume") is None and "resume" in event, "contradictory execution")
    result = disposition(parents[-1], path, review, event)
    if bool(batches) != (path/"batch.json").exists() or (batches and parents[-1][2] == "BOOT_FAIL"):
        result = "unresolved"
    if review["category"] == "engineering" and result == "technical_failure":
        if not batches or not review.get("code_revision") or not review.get("diff"):
            result = "unresolved"
    extra = {}
    if (path/"start.json").exists() or review["last_step"] or (path/"failure-metrics.jsonl").exists():
        try:
            first = failure_prefix(path, reg, review["last_step"])
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            result = "unresolved"
        else:
            if first is not None:
                extra["first_collapse"] = first
                result = "algorithm_outcome"
    if event.get("status") == "nonfinite":
        result = "algorithm_outcome"
    if result == "technical_failure":
        check(review["fix"].strip() and review["validation"].strip() and all(review[k] is True for k in
              ("unchanged_definition", "released", "queue_clear", "balance_checked", "no_reusable_result")),
              "unreviewed or nontechnical failure")
    return dict(attempt_id=reg["attempt_id"], outcome=result, reason=review["category"],
                evidence=manifest(path), **extra)


def disposition(parent, path, review, event):
    """A FAILED row or an operator label alone never makes a run retryable."""
    state, category = parent[2], review["category"]
    status = event.get("status")
    if status == "nonfinite" or event.get("error_type") in ("FloatingPointError", "ArithmeticError"):
        return "algorithm_outcome"
    if list(path.glob("duplicate-*")) or status not in (None, "incomplete", "crashed", "complete"):
        return "unresolved"
    if category == "scheduler" and state in ("NODE_FAIL", "TIMEOUT", "PREEMPTED", "BOOT_FAIL", "OUT_OF_MEMORY"):
        if review["cause"] == state and status in (None, "incomplete"):
            return "technical_failure"
    if state != "FAILED" or parent[3] == "0:0" or not event or not (path/"job.out").is_file():
        return "unresolved"
    log = (path/"job.out").read_bytes()
    if (review.get("log_sha256") != digest(log)
            or review.get("execution_sha256") != file_sha256(path/"failure-execution.json")
            or review.get("diagnosis_sha256") != file_sha256(path/"review-evidence")
              or not all((path/name).is_file() and (path/name).stat().st_size > 0
                         and file_sha256(path/name) == review.get(k)
                         for k, name in (("fix_sha256", "repair.diff"), ("validation_sha256", "validation.log")))):
        return "unresolved"
    proof = {
        "cuda_oom": ("OutOfMemoryError", b"CUDA out of memory"),
        "filesystem": ("OSError", b"Input/output error"),
        "storage_full": ("OSError", b"No space left on device"),
    }.get(review["cause"])
    if (category == "engineering" and proof and status == "crashed"
            and event.get("error_type") == proof[0] and proof[1] in log):
        return "technical_failure"
    if (category == "engineering" and review["cause"] == "teardown_abort" and status == "complete"
            and b"SIGABRT" in log and (path/"exit.json").exists()
            and read(path/"exit.json")["returncode"] != 0):
        return "technical_failure"
    return "unresolved"


def table(root):
    """Capture the complete external register, including active and failed attempts."""
    rows, devices, jobs = [], set(), {}
    for parent in sorted(root.iterdir()):
        check(re.fullmatch("[0-9a-f]{64}", parent.name) and not parent.is_symlink(), "registry layout")
        paths, _ = history(root, parent.name)
        for path in paths:
            reg = read(path/"registration.json")
            if (path/"process.json").exists():
                proc = read(path/"process.json")
                slot = proc["job_id"], proc["device"]
                check(slot not in devices, "duplicate GPU mapping")
                devices.add(slot)
                shared = (proc["batch_id"], proc["node"], proc["partition"], proc["restarts"],
                          file_sha256(path/"terminal.sacct") if (path/"terminal.sacct").exists() else None)
                if proc["job_id"] in jobs:
                    check(proc["partition"] == "c24m170-a100-2" and shared == jobs[proc["job_id"]]
                          and sum(i == slot[0] for i, _ in devices) == 2, "conflicting shared allocation")
                jobs[proc["job_id"]] = shared
            rows.append(dict(cell_id=parent.name, ordinal=reg["ordinal"], attempt_id=reg["attempt_id"],
                             files={f.name: file_sha256(f) for f in sorted(path.iterdir())}))
    return dict(schema="cascade-continuity-e401", count=len(rows), attempts=rows)


def select(path, run, expected):
    root = path.parent.parent
    check(identity(table(root)) == expected, "registry differs from independent complete snapshot")
    paths, selected = history(root, path.parent.name)
    check(path == paths[-1] and isinstance(selected, dict) and selected.get("outcome") == "complete"
          and successful_record(path, run) == selected, "unselected or altered attempt")
    return selected["attempt_id"]


def close_attempt(path, run, accounting, log, review=None, evidence=None, *, repair=None, validation=None):
    """Caller supplies raw scheduler and log captures after termination. No retry here."""
    reg = read(path/"registration.json")
    check(run.name == reg["run_name"] and not (path/"terminal.json").exists(), "attempt already closed")
    def retain(src, name):
        target = path/name
        if not target.exists():
            with target.open("xb") as f:
                f.write(src.read_bytes())
        check(file_sha256(src) == file_sha256(target), "changed evidence "+name)
    retain(accounting, "terminal.sacct")
    if log is not None:
        retain(log, "job.out")
    if review is None:
        record = successful_record(path, run)
    else:
        retain(review, "review.json")
        retain(evidence, "review-evidence")
        if repair is not None and validation is not None:
            retain(repair, "repair.diff")
            retain(validation, "validation.log")
        if (path/"process.json").exists():
            retain(run/"execution.json", "failure-execution.json")
            retain(run/"events.jsonl", "failure-events.jsonl")
            for name in ("metrics.jsonl", "reward_samples.jsonl"):
                if (run/name).exists():
                    retain(run/name, "failure-"+name)
            files = {f.relative_to(run).as_posix(): file_sha256(f)
                     for f in run.rglob("*") if f.is_file()}
            publish(path/"failure-manifest.json", files)
        record = failure_record(path, read(path/"review.json"))
    return publish(path/"terminal.json", record)


def evaluation_identity(adapter, step):
    if adapter is None:
        return {}
    run = adapter.resolve().parent
    spec = read(run/"run.json")
    check(read(run/"execution.json").get("kind", "EXPERIMENT") == "EXPERIMENT"
          and adapter.resolve() == run/f"checkpoint-{step}" and not adapter.is_symlink()
          and spec["s1_source_id"] == os.environ["CASCADE_S1_SOURCE_ID"]
          and re.fullmatch("[a-f0-9]{64}", spec["cell_id"]), "formal checkpoint required")
    from cascade.register import active
    root, snapshot = active()
    paths, _ = history(root, spec["cell_id"])
    expected = os.environ["CASCADE_REGISTER_ID"]
    check(paths and select(paths[-1], run, expected) == spec["attempt_id"], "uncertified adapter")
    return dict(attempt_id=spec["attempt_id"], cell_id=spec["cell_id"], register_id=expected, snapshot_id=snapshot,
                terminal_id=identity(read(paths[-1]/"terminal.json")))


if __name__ == "__main__":
    import sys
    path = Path(os.environ["CASCADE_ATTEMPT"])
    action, *args = sys.argv[1:]
    if action == "bind":
        bind(path, *args)
    elif action == "batch":
        batch(path, os.environ)
    elif action == "exit":
        info = read(path/"batch.json")
        check(os.environ["SLURM_JOB_ID"] == info["job_id"], "wrong job")
        publish(path/"exit.json", dict(attempt_id=info["attempt_id"], job_id=info["job_id"],
                                       returncode=int(args[0]), exit_ns=time_ns()))
    else:
        raise SystemExit("Unknown continuity operation")
