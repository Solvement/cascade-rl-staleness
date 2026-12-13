"""Seal only a clean e362 replacement. Always read the original course evidence."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

from cascade.provenance import QWEN, checkpoint_record, content_id, file_sha256


def require(ok, message):
    if not ok:
        raise ValueError(f"Invalid S1 source: {message}")


def read(path):
    return json.loads(path.read_bytes())


def terminal(raw, job, started, ended, restarts):
    """TZ=UTC sacct -D -nP -j ID -o JobID,DBIndex,State,ExitCode,Start,End."""
    def nanos(value):
        require(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?",
                             value), "invalid accounting time")
        stamp = datetime.fromisoformat(value).replace(tzinfo=timezone.utc)
        return int(stamp.replace(microsecond=0).timestamp())*10**9 + stamp.microsecond*1000

    parents, steps = {}, []
    for line in raw.splitlines():
        jid, db, state, rc, start, end = line.split("|")
        require(jid in (job, job+".batch", job+".extern") and re.fullmatch("[0-9]+:[0-9]+", rc)
                and (re.fullmatch("[1-9][0-9]*", db) or (not db and jid != job)), "unknown allocation")
        start, end = nanos(start), nanos(end)
        require(start <= end, "negative duration")
        if jid == job:
            require(db not in parents, "duplicate allocation")
            parents[db] = (state, rc, start, end)
        else:
            steps.append((jid, db, state, rc, start, end))
    ordered = sorted(parents, key=lambda i: parents[i][2])
    require(len(ordered) == restarts+1 and all(
        parents[a][0] == "REQUEUED" and parents[a][2] < parents[b][2]
        and parents[a][3] <= parents[b][2] for a,b in zip(ordered, ordered[1:])),
        "ambiguous chronology or restart count")
    final = ordered[-1]
    state, rc, start, end = parents[final]
    def outcome(jid):
        return dict(job_id=jid, state="COMPLETED", exit_code="0:0")
    def contains_process(start, end):
        return start < end and start <= started < ended < end+10**9
    require((state, rc) == ("COMPLETED", "0:0") and contains_process(start, end),
            "one completed parent required")
    seen = set()
    for jid, db, state, rc, start, end in steps:
        matches = [pid for pid, (_, _, first, last) in parents.items()
                   if (not db or pid == db) and first <= start <= last and end <= last+2*10**9]
        require(len(matches) == 1, "ambiguous step owner")
        owner, = matches
        require((jid, owner) not in seen and (state, rc) == ("COMPLETED", "0:0"), "step or exit")
        seen.add((jid, owner))
        if jid == job+".batch":
            require(owner == final and contains_process(start,end), "unexpected batch or application time")
    require((job+".batch", final) in seen, "missing batch")
    return outcome(job), outcome(job+".batch")


def seal(run, model_id):
    run = Path(run).resolve(strict=True)
    p = run/"checkpoint-96"
    require(not p.is_symlink() and p.is_dir(), "expected original checkpoint-96")
    spec, event = read(run/"run.json"), read(run/"execution.json")
    job = event.get("job_id")
    require(isinstance(job, str) and re.fullmatch("[1-9][0-9]+", job) and job != "76343", "job identity")
    require(event.get("schema") == "cascade-execution-v2.1"
            and event.get("status") == "complete" and event.get("steps") == 96
            and event["resume"] is None and event["adapter_root"] == str(run)
            and not event.get("error_type"), "application outcome")
    base = content_id(QWEN["sha256"])
    fixed = dict(stage="S1", k=1, seed=100, model_id=base,
                 data_sha256="514ba66be50175e3e63adfea2004ff1955628c3d3df4fe6f60dd6f71b42ecb02")
    require(all(event.get(k) == spec.get(k) == v and type(event[k]) is type(spec[k]) is type(v)
                for k, v in fixed.items()), "source mismatch")
    params = dict(batch=8, microbatch=2, domain="if", beta=0.0, full=False, repeat=False,
                  length=2048, learning_rate=1e-5, warmup_steps=10, model_sha256=QWEN["sha256"])
    require(all(spec.get(k) == v and type(spec[k]) is type(v) for k, v in params.items()),
            "wrong training parameters")
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", run.name) and
            all(o.get("kind", "EXPERIMENT") == "EXPERIMENT" and o.get("diagnostic_only", False) is False
                for o in (spec, event, read(p/"checkpoint.json"))), "not a replacement")
    records = [json.loads(line) for line in (run/"events.jsonl").read_bytes().splitlines()]
    require(len(records) == 2 and records[1] == event and records[0] == dict(
        {k: v for k, v in event.items() if k != "ended_ns"}, status="incomplete"), "execution history")
    acct = run/"s1-terminal.sacct"
    log = run.parent.parent/"logs"/f"{job}.out"
    lines = log.read_text(errors="replace").splitlines()
    banner = re.match(rf"Job {job} {re.escape(run.name)} node=\S+ restarts=(0|[1-9][0-9]*) ",
                      lines[0] if lines else "")
    require(banner and sum(f.startswith("restarts=") for f in lines[0].split()) == 1 and
            sum(bool(re.match(r"Job [0-9]+ ", x)) for x in lines) == 1 and
            sum("Closed 2 vLLM V0 pools with zero outstanding blocks" in x for x in lines) == 1
            and not any(re.search("SIGABRT|SIGSEGV|Aborted|raw_delete|Traceback|ChildFailedError|"
                                  "allocations remain|Segmentation fault|CUDA error|out of memory|"
                                  "CANCELLED|non[- ]zero exit", x, re.I)
                        for x in lines), "missing or failed process log")
    parent, batch = terminal(acct.read_text(), job, event["started_ns"], event["ended_ns"],
                             int(banner.group(1)))
    manifest = {f.name: file_sha256(f) for f in p.iterdir() if f.is_file() and not f.is_symlink()}
    require({"adapter_config.json", "adapter_model.safetensors", "checkpoint.json", "trainer_state.json",
             "scheduler.pt", "optimizer.pt", "cascade_rollout.pt", "rng_state.pth"} <= manifest.keys()
            and len(manifest) == len(list(p.iterdir())), "incomplete checkpoint")
    rec = read(p/"checkpoint.json")
    state = read(p/"trainer_state.json")
    require(rec == checkpoint_record(p, 96, spec) and state["global_step"] == state["max_steps"] == 96
            and read(p/"adapter_config.json")["r"] == 64, "checkpoint identity")
    return dict(schema="cascade-s1-source-v1", run_name=run.name, job_id=job, step=96,
                base_id=base, model_id=model_id, adapter_id=rec["adapter_id"],
                checkpoint_sha256=content_id(manifest), run_sha256=file_sha256(run/"run.json"),
                execution_sha256=file_sha256(run/"execution.json"), sacct_sha256=file_sha256(acct),
                log_sha256=file_sha256(log), job=parent, batch=batch)


def verify_source(report, model):
    require(report.get("diagnostic_only") is False and report.get("kind","EXPERIMENT") == "EXPERIMENT",
            "missing or diagnostic marker")
    anchor = os.environ.get("CASCADE_S1_SOURCE_ID")
    external = os.environ.get("CASCADE_S1_SOURCE_ID_FILE")
    path = os.environ.get("CASCADE_S1_RUN")
    require(path and anchor and external and re.fullmatch("[0-9a-f]{64}", anchor)
            and anchor == report.get("s1_source_id")
            and anchor == content_id(report.get("s1_source")), "independent source ID")
    try:
        f = Path(external)
        require(f.is_file() and not f.is_symlink() and f.stat().st_nlink == 1
                and all(not f.resolve().is_relative_to(root.resolve()) for root in (model, Path(path)))
                and f.read_bytes() in {anchor.encode()+s for s in (b"", b"\n", b"\r\n")},
                "expected separately archived source ID")
        source = seal(path, report["model_id"])
        require(anchor == content_id(source) and report["adapter_sha256"] == file_sha256(
            Path(path)/"checkpoint-96"/"adapter_model.safetensors"), "changed original evidence")
    except (OSError, KeyError, TypeError) as error:
        raise ValueError("Missing or invalid S1 evidence") from error
    return anchor
