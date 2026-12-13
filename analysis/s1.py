"""Verify e362 against a separately frozen ID and local copies of source files."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
import re

from .inputs import read_object, records, require, sha, string
from .pool import digest

IF_TRAIN = "514ba66be50175e3e63adfea2004ff1955628c3d3df4fe6f60dd6f71b42ecb02"
S1_PARAMETERS = {
    "stage": "S1",
    "seed": 100,
    "k": 1,
    "batch": 8,
    "microbatch": 2,
    "length": 2048,
    "domain": "if",
    "data_sha256": IF_TRAIN,
    "beta": 0.0,
    "repeat": False,
    "full": False,
    "learning_rate": 1e-5,
    "warmup_steps": 10,
}
REQUIRED_CHECKPOINT = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "checkpoint.json",
    "trainer_state.json",
    "scheduler.pt",
    "optimizer.pt",
    "rng_state.pth",
    "cascade_rollout.pt",
}


@dataclass(frozen=True)
class S1Files:
    expected: Path
    run: Path
    sacct: Path
    log: Path
    candidate: Path
    archive: bool = False
    manifest: Path | None = None
    ledger: Path | None = None
    head: Path | None = None
    pilot: Path | None = None
    ifeval_protocol: Path | None = None
    ifeval_base: Path | None = None
    ifeval_originals: Path | None = None


def add_source_args(parser):
    parser.add_argument(
        "--ifeval-protocol",
        type=Path,
        help="independently frozen e440 ifeval_protocol.json",
    )
    group = parser.add_argument_group("formal S1 provenance (offline files)")
    group.add_argument(
        "--ifeval-base", type=Path, help="e456 rescored 76450 summary.json"
    )
    group.add_argument(
        "--ifeval-originals", type=Path, help="retained base or B0 generation directory"
    )
    group.add_argument("--s1-source-id-file", type=Path, help="independent frozen ID")
    group.add_argument(
        "--s1-run", type=Path, help="S1 directory containing checkpoint-96"
    )
    group.add_argument("--s1-sacct", type=Path, help="archived accounting records")
    group.add_argument("--s1-log", type=Path, help="archived process log")
    stage2 = parser.add_argument_group("Stage-2 continuity (offline files)")
    stage2.add_argument(
        "--stage2-manifest", type=Path, help="original E0 manifest for replay"
    )
    stage2.add_argument(
        "--stage2-ledger", type=Path, help="independent Stage-2 archive"
    )
    stage2.add_argument(
        "--stage2-head-file",
        type=Path,
        help="independently retained latest snapshot ID",
    )
    stage2.add_argument(
        "--pilot-protocol", type=Path, help="separately frozen pre-P1 configuration"
    )
    stage2.add_argument(
        "--archive",
        action="store_true",
        help="pre-e401 replay only, output labeled HISTORICAL",
    )


def source_files(args, candidate):
    fields = args.s1_source_id_file, args.s1_run, args.s1_sacct, args.s1_log
    archives = (
        args.stage2_manifest,
        args.stage2_ledger,
        args.stage2_head_file,
        args.pilot_protocol,
        args.ifeval_protocol,
        args.ifeval_base,
        args.ifeval_originals,
    )
    if not any(fields) and not any(archives):
        return None
    require(all(fields) and candidate is not None, "incomplete S1 source arguments")
    require(
        not args.archive or not any(archives),
        "cannot combine historical replay with Stage-2 verification",
    )
    return S1Files(*fields, candidate.parent, args.archive, *archives)


def independent_id(files, roots):
    require(isinstance(files, S1Files), "missing independent S1 source evidence")
    path = files.expected
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_nlink == 1
        and all(
            not path.resolve().is_relative_to(root.resolve())
            for root in (*roots, files.run, files.candidate)
        ),
        "expected S1 source ID must be independently archived outside the candidate",
    )
    value = path.read_bytes()
    require(
        re.fullmatch(rb"[0-9a-f]{64}(?:\r?\n)?", value), "invalid frozen S1 source ID"
    )
    return value.strip().decode("ascii")


def file_hash(path):
    """Stream checkpoint files without loading any serialized model."""
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_hashes(run, source, merge):
    folder = run / "checkpoint-96"
    require(folder.is_dir() and not folder.is_symlink(), "missing S1 checkpoint-96")
    hashes = {}
    for path in folder.iterdir():
        require(path.is_file() and not path.is_symlink(), "invalid S1 checkpoint entry")
        hashes[path.name] = file_hash(path)
    adapter = ("adapter_model.safetensors", "adapter_config.json")
    require(
        digest(hashes) == source["checkpoint_sha256"]
        and REQUIRED_CHECKPOINT <= hashes.keys()
        and merge.get("adapter_sha256") == hashes[adapter[0]]
        and digest({name: hashes[name] for name in adapter}) == source["adapter_id"],
        "S1 checkpoint or adapter mismatch",
    )
    return hashes


def verify_source(merge, files, roots):
    source = merge.get("s1_source")
    source_id = merge.get("s1_source_id")
    require(
        isinstance(source, dict)
        and source.get("schema") == "cascade-s1-source-v1"
        and merge.get("kind", "EXPERIMENT") == "EXPERIMENT"
        and source.get("kind", "EXPERIMENT") == "EXPERIMENT"
        and source.get("diagnostic_only", False) is False
        and sha(source_id)
        and digest(source) == source_id
        and source.get("base_id") == merge["source_id"]
        and source.get("model_id") == merge["model_id"]
        and type(source.get("step")) is int
        and source["step"] == 96
        and all(
            sha(source.get(key))
            for key in (
                "adapter_id",
                "checkpoint_sha256",
                "run_sha256",
                "execution_sha256",
                "sacct_sha256",
                "log_sha256",
            )
        ),
        "missing or inconsistent S1 source binding",
    )
    job = source.get("job_id")
    name = source.get("run_name")
    require(
        string(job)
        and re.fullmatch(r"[1-9][0-9]+", job)
        and job != "76343"
        and string(name)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
        and source.get("job") == dict(job_id=job, state="COMPLETED", exit_code="0:0")
        and source.get("batch")
        == dict(job_id=job + ".batch", state="COMPLETED", exit_code="0:0"),
        "ineligible S1 source job or batch",
    )
    require(independent_id(files, roots) == source_id, "unexpected frozen S1 source ID")
    require(files.run.name == name, "S1 source run name mismatch")
    try:
        hashes = checkpoint_hashes(files.run, source, merge)
        process = check_process(files.run, source, hashes)
        check_terminal(files, source, process=process)
    except OSError as exc:
        raise ValueError("inaccessible S1 source evidence") from exc


def hashed_record(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"S1 source mismatch for {path.name}")
    return read_object(data.decode("utf-8"), path.name)


def check_process(run, source, hashes):
    spec = hashed_record(run / "run.json", source["run_sha256"])
    event = hashed_record(run / "execution.json", source["execution_sha256"])
    checkpoint = run / "checkpoint-96"
    record = hashed_record(checkpoint / "checkpoint.json", hashes["checkpoint.json"])
    for obj in (spec, event, record):
        require(
            obj.get("model_id") == source["base_id"]
            and obj.get("kind", "EXPERIMENT") == "EXPERIMENT"
            and obj.get("diagnostic_only", False) is False,
            "S1 source base or diagnostic mismatch",
        )
    require(
        all(
            type(spec.get(k)) is type(v) and spec[k] == v
            for k, v in S1_PARAMETERS.items()
        )
        and digest(spec.get("model_sha256")) == source["base_id"],
        "wrong S1 source run",
    )
    require(
        event.get("schema") == "cascade-execution-v2.1"
        and event.get("job_id") == source["job_id"]
        and event.get("status") == "complete"
        and type(event.get("started_ns")) is int
        and type(event.get("ended_ns")) is int
        and 0 < event["started_ns"] < event["ended_ns"]
        and type(event.get("steps")) is int
        and event["steps"] == 96
        and event.get("error_type") is None
        and "resume" in event
        and event["resume"] is None
        and all(
            event.get(key) == spec.get(key)
            and type(event.get(key)) is type(spec.get(key))
            for key in ("stage", "seed", "k", "data_sha256")
        ),
        "incomplete or mismatched S1 execution",
    )
    first = dict(event, status="incomplete")
    del first["ended_ns"]
    require(
        digest(list(records(run / "events.jsonl"))) == digest([first, event]),
        "unexpected S1 execution history",
    )
    root = event.get("adapter_root")
    require(
        string(root)
        and root.replace("\\", "/").split("/")[-1] == source["run_name"]
        and set(record) == {"step", "adapter", "adapter_id", "model_id"}
        and type(record.get("step")) is int
        and record["step"] == 96
        and record.get("adapter_id") == source["adapter_id"]
        and string(record.get("adapter"))
        and record["adapter"].replace("\\", "/")
        == root.replace("\\", "/") + "/checkpoint-96",
        "wrong S1 checkpoint identity",
    )
    config = hashed_record(
        checkpoint / "adapter_config.json", hashes["adapter_config.json"]
    )
    require(type(config.get("r")) is int and config["r"] == 64, "wrong S1 adapter rank")
    state = hashed_record(
        checkpoint / "trainer_state.json", hashes["trainer_state.json"]
    )
    require(
        all(
            type(state.get(key)) is int and state[key] == 96
            for key in ("global_step", "max_steps")
        ),
        "S1 trainer did not reach step 96",
    )
    return event["started_ns"], event["ended_ns"]


@dataclass(frozen=True)
class Allocation:
    index: str
    state: str
    exit_code: str
    start: datetime
    end: datetime

    def contains(self, step):
        # Same end-time allowance as the archived IF8 accounting check.
        return (
            (not step.index or step.index == self.index)
            and self.start <= step.start <= self.end
            and step.end - self.end <= timedelta(seconds=2)
        )

    def contains_process(self, process):
        # UTC sacct end times have second precision. Preserve integer ns at the boundary.
        if process is None:
            return True  # Standalone chronology check without source authorization.
        epoch = datetime(1970, 1, 1)
        start = (self.start - epoch) // timedelta(microseconds=1) * 1000
        end = (self.end - epoch) // timedelta(microseconds=1) * 1000
        return start <= process[0] < process[1] < end + 1_000_000_000


def timestamp(value):
    require(
        re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?",
            value,
        ),
        "missing or imprecise S1 accounting timestamp",
    )
    return datetime.fromisoformat(value)


def accounting_rows(raw, job):
    """Parse the entire -D -nP capture without dropping rows or choosing by order."""
    parents = {}
    steps = []
    for line in raw.decode("ascii").splitlines():
        fields = line.split("|")
        require(len(fields) == 6, "expected six S1 accounting columns")
        identity, index, state, code, start, end = fields
        require(
            identity in (job, job + ".batch", job + ".extern")
            and (index == "" and identity != job or re.fullmatch(r"[1-9][0-9]*", index))
            and re.fullmatch(r"[0-9]+:[0-9]+", code),
            "unexpected S1 job, DBIndex or exit code",
        )
        row = Allocation(index, state, code, timestamp(start), timestamp(end))
        require(row.start <= row.end, "reversed S1 accounting interval")
        if identity == job:
            require(index not in parents, "duplicate S1 parent DBIndex")
            parents[index] = row
        else:
            steps.append((identity, row))
    return sorted(parents.values(), key=lambda row: row.start), steps


def check_allocations(raw, job, restarts, *, process=None):
    parents, steps = accounting_rows(raw, job)
    require(len(parents) == restarts + 1, "S1 parent count differs from log restarts")
    for prev, current in zip(parents, parents[1:]):
        require(
            prev.state == "REQUEUED"
            and prev.start < current.start
            and prev.end <= current.start,
            "overlapping or non-requeued prior S1 allocation",
        )
    final = parents[-1]
    require(
        final.state == "COMPLETED"
        and final.exit_code == "0:0"
        and final.start < final.end
        and final.contains_process(process),
        "final S1 job must have COMPLETED 0:0",
    )
    seen = set()
    for identity, step in steps:
        owners = [p for p in parents if p.contains(step)]
        require(len(owners) == 1, "ambiguous or unbound S1 accounting step")
        parent = owners[0]
        key = (parent.index, identity)
        require(key not in seen, "duplicate S1 accounting step")
        seen.add(key)
        if identity == job + ".batch":
            require(
                parent == final
                and step.state == "COMPLETED"
                and step.exit_code == "0:0"
                and step.start < step.end
                and step.contains_process(process),
                "S1 .batch must run only on the final allocation and exit COMPLETED 0:0",
            )
        else:
            require(
                step.state == "COMPLETED" and step.exit_code == "0:0",
                "invalid S1 .extern record",
            )
    require((final.index, job + ".batch") in seen, "missing final S1 .batch")


def check_terminal(files, source, *, process):
    accounting = files.sacct.read_bytes()
    log = files.log.read_bytes()
    require(
        sha256(accounting).hexdigest() == source["sacct_sha256"]
        and sha256(log).hexdigest() == source["log_sha256"],
        "S1 source terminal evidence mismatch",
    )
    job = source["job_id"]
    header = log.partition(b"\n")[0]
    banner = re.match(
        rb"Job "
        + job.encode()
        + b" "
        + re.escape(source["run_name"].encode())
        + rb" node=\S+ restarts=(0|[1-9][0-9]*) ",
        header,
    )
    require(
        banner
        and len(re.findall(rb"^Job [0-9]+ ", log, flags=re.M)) == 1
        and sum(field.startswith(b"restarts=") for field in header.split()) == 1
        and log.count(b"Closed 2 vLLM V0 pools with zero outstanding blocks") == 1
        and not re.search(
            rb"raw_delete|SIGABRT|SIGSEGV|Aborted|Traceback|allocations remain|"
            rb"ChildFailedError|Segmentation fault|CUDA error|"
            rb"out of memory|CANCELLED|non[- ]zero exit",
            log,
            re.I,
        ),
        "mismatched or failed S1 process log",
    )
    check_allocations(accounting, job, int(banner[1]), process=process)
