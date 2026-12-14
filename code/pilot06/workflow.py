"""Single-host receipts, prerequisites and one-shot process supervision. No retries."""
import json
import random
import secrets
import subprocess
import sys
import tarfile
import time

from cascade import continuity as c, math_pool
from cascade.provenance import adapter_id, file_sha256, model_fingerprint
from . import scoring, training
from .inputs import (BASE_ID, EXPERIMENT, TIMING, E456, ROOT, files, require, runtime, verify_inputs)


def name(stage, k=None, seed=None):
    if stage == "I1":
        require(type(k) is int and k in (1, 4) and type(seed) is int and seed in (1, 2, 3), "Invalid I1 cell")
        return f"I1-k{k}-s{seed}"
    require(stage in ("base", "S1", "eval"), "Invalid stage")
    return stage


def check(root):
    info = c.read(root/"inputs.json")
    require(info == verify_inputs(root), "Environment, code or inputs changed")
    return inspected(info)


def inspected(info):
    return dict(environment=runtime(), inputs_id=c.identity(info), base_model_id=BASE_ID, ifeval_protocol_id=E456)


def complete(path, protocol_id, *, selected=None):
    term = c.read(path/"terminal.json")
    require(term["status"] == "complete" and type(term["returncode"]) is int and term["returncode"] == 0 and
            term["protocol_id"] == protocol_id, f"{path.name} not verified")
    root = next((p for p in path.parents if (p/".pilot06.lock").is_file()), None)
    require(root is not None, "No campaign root")
    evidence = root/"evidence"/path.relative_to(root)
    reg = c.read(evidence/"registration.json")
    require(files(evidence) == term["evidence"] and c.identity(reg) == term["registration_id"]
            and reg["path"] == path.relative_to(root).as_posix()
            and reg["attempt_id"] == term["attempt_id"] and reg["binding"]["protocol_id"] == protocol_id,
            "Changed independent evidence")
    if selected is None:
        actual = files(path)
        actual.pop("terminal.json")
        require(term["files"] == actual, "Changed result tree")
    else:
        for key in selected:
            require(file_sha256(path/key) == term["files"][key], "Changed "+key)
    return term


def smoke_id(inspected):
    return c.identity({**TIMING, **inspected})


def design(info, pairs, smoke, timestamp, schedule="full"):
    require(type(pairs) is int and pairs in (2, 3), "Only 2 or 3 paired seeds")
    require("schedule" not in info and (schedule == "full" or schedule == "sparse" and pairs == 2),
            "Unknown schedule or sparse schedule without two pairs")
    rng = random.Random(20261213)
    order = [name("I1", k, seed) for seed in range(1, pairs+1) for k in rng.choice([[1, 4], [4, 1]])]
    plan = dict(EXPERIMENT, **info, frozen_at_ns=timestamp, pairs=pairs, seeds=list(range(1, pairs+1)),
                execution_order=order, order_seed=20261213,
                ks=[1, 4], math_pool=math_pool.descriptor(), steps=144, s1_steps=96, batch=8,
                learning_rate=1e-5, eval_steps=list(range(0, 145, 16)), save_steps=8, smoke=smoke,
                s1_seed=100, generations=8, recipe=training.SPEC, required_gain=28, matched=False)
    if schedule == "sparse":
        plan.update(schedule="sparse", eval_steps=[0, 16, 144])
    return plan


def freeze(root, info, pairs, schedule="full"):
    smoke = {}
    for label in ("S1", "I1-k1-s1", "I1-k4-s1", "eval"):
        path = root/"smoke"/label
        term = complete(path, smoke_id(info))
        require(term["kind"] == "TIMING", "Expected timing only")
        smoke[label] = file_sha256(path/"terminal.json")
    p = design(info, pairs, smoke, time.time_ns(), schedule)
    result = dict(p, protocol_id=c.identity(p))
    # Preserve the exact full protocol. A separate create-only receipt also binds
    # the operator's selection if protocol.json is replaced with another valid plan.
    if (root/"protocol.json").exists():
        raise FileExistsError("Protocol already frozen")
    c.publish(root/"evidence/freeze.json", {"protocol_id": result["protocol_id"]})
    c.publish(root/"protocol.json", result)
    return result


def protocol(root, info):
    p = c.read(root/"protocol.json")
    expected = design(info, p["pairs"], p["smoke"], p["frozen_at_ns"], p.get("schedule", "full"))
    key = c.identity(expected)
    # Dict comparison alone accepts JSON true for 1 and 16.0 for 16.
    require(c.canonical(p) == c.canonical(dict(expected, protocol_id=key))
            and (root/"protocol.json").read_bytes() == c.canonical(p) + b"\n"
            and c.read(root/"evidence/freeze.json") == {"protocol_id": key}
            and type(p["frozen_at_ns"]) is int
            and 0 < p["frozen_at_ns"] <= time.time_ns(),
            "Changed experiment protocol")
    labels = ("S1", "I1-k1-s1", "I1-k4-s1", "eval")
    require(set(p["smoke"]) == set(labels) and all(
        file_sha256(root/"smoke"/label/"terminal.json") == p["smoke"][label] for label in labels),
        "Timing receipts missing or changed")
    return p


def require_i1(plan, k, seed, step=None):
    name("I1", k, seed)
    require(seed in plan["seeds"], "Seed outside predeclared pairs")
    if step is not None:
        require(type(step) is int and step in plan["eval_steps"][1:],
                "I1 evaluation outside frozen schedule")


def verify_phase(root, relative, binding, phases):
    """Recheck the frozen selection before the individual phase touches a device."""
    info = inspected(c.read(root/"inputs.json"))
    if binding["kind"] == "TIMING":
        require(relative.startswith("smoke/") and not (root/"protocol.json").exists()
                and binding["protocol_id"] == smoke_id(info), "Invalid timing attempt")
        return
    plan = protocol(root, info)
    require(binding["protocol_id"] == plan["protocol_id"], "Phase protocol mismatch")
    if binding["stage"] == "I1" or relative.startswith(("eval/I1-", "runs/I1-")):
        require(binding["stage"] == "I1" and binding["kind"] == "EXPERIMENT", "Invalid I1 identity")
        k, seed = binding["k"], binding["seed"]
        label = name("I1", k, seed)
        step = binding.get("step")
        require_i1(plan, k, seed, step)
        if step is None:
            require(relative == f"runs/{label}" and phases == ["train"], "Invalid I1 training phase")
        else:
            require(relative == f"eval/{label}/{step:03}" and phases == ["panel", "kl"],
                    "Invalid I1 evaluation phase")


def source(root, key):
    dest = root/"merged"
    t = complete(dest, key)
    report = c.read(dest/"merge.json")
    fingerprint = model_fingerprint(dest)
    model_id = c.identity(fingerprint)
    original = training.origin(root, model_id)
    require(original == report["s1_source"] and c.identity(original) == report["s1_source_id"]
            and t["attempt_id"] == original["attempt_id"] == report["attempt_id"]
            and t["protocol_id"] == original["protocol_id"] == report["protocol_id"] == key
            and t["model_id"] == report["model_id"] == model_id != BASE_ID and report["examples"] == 8
            and t["s1_source_id"] == report["s1_source_id"] and report["model_sha256"] == fingerprint
            and report["adapter_id"] == adapter_id(root/"runs/S1/checkpoint-96")
            and report["kind"] == "EXPERIMENT"
            and 0 <= report["merged_to_reload_max_abs"] <= .001 and 0 <= report["repeat_max_abs"] <= .001,
            "Invalid S1 merge evidence")
    complete(root/"runs/S1", key, selected=(
        "execution.json", "run.json", "metrics.jsonl", "reward_samples.jsonl", "checkpoint-96/checkpoint.json"))
    return report


def require_gate(root, key, s1):
    dirs = [root/"eval"/s/"000" for s in ("base", "S1")]
    for d in dirs:
        complete(d, key)
    base, merged = [c.read(d/"summary.json") for d in dirs]
    proof = scoring.gate(base, merged)
    require(c.read(dirs[1]/"gate.json") == proof and proof["passed"] is True
            and base["model_id"] == BASE_ID and merged["model_id"] == s1["model_id"]
            and merged["s1_source_id"] == s1["s1_source_id"], "S1 below +28 or different source")


def cell(root, a, info):
    action, stage = a.action, getattr(a, "stage", None)
    smoke = action == "smoke"
    train = action == "train" or (smoke and stage != "eval")
    k, seed = getattr(a, "k", None), getattr(a, "seed", None)
    step = getattr(a, "step", None)
    if stage == "I1":
        if smoke:
            require(seed is None, "Smoke fixes seed 1")
            seed = 1
        name(stage, k, seed)
        require((action == "evaluate") == (step is not None), "Missing or unexpected evaluation step")
    else:
        require(k is None and seed is None and step is None, "Unexpected cell override")
        if stage == "S1" or action in ("merge", "bank"):
            k, seed, stage = 1, 100, "S1"
        if action == "probe":
            seed, stage = 42, "probe"
    if smoke:
        require(not (root/"protocol.json").exists(), "Timing only before freeze")
        key = smoke_id(info)
        path = root/"smoke"/name(stage, k, seed)
        if stage == "eval":
            for label in ("S1", "I1-k1-s1", "I1-k4-s1"):
                complete(root/"smoke"/label, key)
    else:
        p = protocol(root, info)
        key = p["protocol_id"]
        if stage == "I1":
            require_i1(p, k, seed, step)
        if action == "evaluate":
            path = root/"eval"/name(stage, k, seed)/f"{step or 0:03}"
        elif action == "train":
            path = root/"runs"/name(stage, k, seed)
        else:
            path = root/{"merge": "merged", "bank": "bank", "probe": "probe"}[action]
    require(not path.exists(), "Attempt already exists. Preserve it for review")
    b = dict(TIMING if smoke else EXPERIMENT, stage=stage, k=k, seed=seed, model_id=BASE_ID,
             s1_source_id=None, protocol_id=key, ifeval_protocol_id=E456, adapter_id=None,
             attempt_id=secrets.token_hex(32) if train else key)
    if action == "evaluate" or (smoke and stage == "eval"):
        b.update(step=step or 0)
        if smoke:
            b.update(adapter_id=adapter_id(scoring.adapter(root, b)))
    if not smoke and stage != "base":
        if action == "train" and stage == "S1":
            complete(root/"eval/base/000", key)
        elif action == "merge":
            term = complete(root/"runs/S1", key)
            require(term["verified_steps"] == 96 and term["kind"] == "EXPERIMENT", "Require successful S1")
            b.update(attempt_id=term["attempt_id"])
        else:
            s1 = source(root, key)
            b.update(s1_source_id=s1["s1_source_id"], model_id=s1["model_id"])
            if stage == "S1":
                b.update(attempt_id=s1["attempt_id"])
            if action == "evaluate":
                complete(root/"bank", key)
                if stage == "S1":
                    complete(root/"eval/base/000", key)
            if stage in ("I1", "probe"):
                require_gate(root, key, s1)
                if action == "probe":
                    b.update(kind="DIAGNOSTIC")
                else:
                    term = complete(root/"probe", key)
                    require(term["s1_source_id"] == s1["s1_source_id"], "Probe of another model")
                    if action == "train":
                        pos = p["execution_order"].index(path.name)
                        if pos:
                            prev = p["execution_order"][pos-1]
                            for s in p["eval_steps"][1:]:
                                prior = complete(root/"eval"/prev/f"{s:03}", key,
                                                 selected=("kl.json", "summary.json"))
                                require(prior["s1_source_id"] == b["s1_source_id"] and prior["step"] == s,
                                        "Preceding cell missing or different S1")
                    if action == "evaluate":
                        run = root/"runs"/name(stage, k, seed)
                        ck = scoring.adapter(root, b)
                        keys = ["run.json", "execution.json", "metrics.jsonl", "reward_samples.jsonl",
                                *((ck.relative_to(run)/n).as_posix() for n in
                                  ("adapter_model.safetensors", "adapter_config.json", "checkpoint.json"))]
                        term = complete(run, key, selected=keys)
                        b.update(attempt_id=term["attempt_id"], adapter_id=adapter_id(ck))
                        record = c.read(ck/"checkpoint.json")
                        require(term["verified_steps"] == 144 and term["s1_source_id"] == b["s1_source_id"]
                                and all(term[x] == b[x] for x in ("k", "seed", "stage", "model_id"))
                                and all(record[x] == b[x] for x in ("attempt_id", "adapter_id", "model_id", "step")),
                                "Checkpoint crossed attempts or policies")
    phases = (["train"] if train else ["panel", "bank", "kl"] if smoke
              else ["panel"] + ([] if stage == "base" else ["kl"]) if action == "evaluate"
              else [action])
    return path, b, phases


def run_process(root, path, phase, plan_id, lock_fd):
    log = path/f"{phase}.log"
    start = time.monotonic()
    with log.open("xb") as f:
        rc = subprocess.run([sys.executable, "-B", "-u", "-m", "pilot06.worker", str(root),
                             str(path.relative_to(root)), phase, plan_id, str(lock_fd)],
                            pass_fds=(lock_fd,),
                            cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    event = dict(phase=phase, returncode=rc, elapsed_seconds=time.monotonic()-start, ended_ns=time.time_ns(),
                 log_sha256=file_sha256(log))
    c.publish(path/f"{phase}.exit.json", event)
    print(json.dumps(event), flush=True)
    return rc


def dispatch(root, a, info, lock_fd):
    path, b, phases = cell(root, a, info)
    path.mkdir(parents=True, exist_ok=False)
    evidence = root/"evidence"/path.relative_to(root)
    evidence.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    reg = dict(binding=b, phases=phases, attempt_id=b["attempt_id"], registered_ns=time.time_ns(),
               path=path.relative_to(root).as_posix())
    if phases == ["train"]:
        cell_spec = training.recipe(b)
        reg.update(cell=cell_spec, cell_id=c.identity(cell_spec))
    plan_id = c.publish(evidence/"registration.json", reg)
    rc, extra, status = None, {}, "unresolved"
    try:
        for phase in phases:
            rc = run_process(root, path, phase, plan_id, lock_fd)
            if phase == "train" and (not rc or (path/"metrics.jsonl").exists()):
                extra = training.finalize(path, evidence, b, rc)
                if extra["first_collapse"] is not None:
                    status = "algorithm_outcome"
                    raise RuntimeError("Reward collapse, retain this outcome and stop for review")
            if rc != 0:
                raise RuntimeError(f"{phase} exited {rc}. Preserve evidence, no automatic retry")
        if phases == ["panel", "bank", "kl"]:
            c.publish(path/"timing.json", scoring.timing_report(path, time.monotonic()-started))
        if a.action == "evaluate" and b["stage"] == "S1":
            proof = scoring.gate(c.read(root/"eval/base/000/summary.json"), c.read(path/"summary.json"))
            c.publish(path/"gate.json", proof)
            print(json.dumps(proof), flush=True)
        status = "complete"
    finally:
        term = dict(b, **extra, registration_id=plan_id, status=status, returncode=rc,
                    ended_ns=time.time_ns(), elapsed_seconds=time.monotonic()-started,
                    evidence=files(evidence), files=files(path))
        if status == "complete" and a.action == "merge":
            report = c.read(path/"merge.json")
            term.update(model_id=report["model_id"], s1_source_id=report["s1_source_id"])
        c.publish(path/"terminal.json", term)
    return dict(path=reg["path"], status=status, elapsed_seconds=term["elapsed_seconds"],
                terminal_sha256=file_sha256(path/"terminal.json"))


def archive(root, output, weights):
    require(root.is_dir() and not output.resolve().is_relative_to(root), "Choose a new file outside root")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "x:gz", dereference=True, compresslevel=1) as tar:
        for top in ("inputs.json", "protocol.json", "runs", "evidence", "merged", "bank", "smoke", "probe", "eval"):
            first = root/top
            if not first.exists():
                continue
            for p in sorted(first.rglob("*")) if first.is_dir() else [first]:
                require(not p.is_symlink() and p.resolve().is_relative_to(root), "Unsafe archive source")
                light = (p.suffix in (".json", ".jsonl", ".log", ".csv", ".txt")
                         and p.name not in ("tokenizer.json", "vocab.json", "merges.txt"))
                if p.is_file() and (weights or light):
                    tar.add(p, arcname=p.relative_to(root).as_posix(), recursive=False)
    return dict(sha256=file_sha256(output), bytes=output.stat().st_size, weights=weights)
