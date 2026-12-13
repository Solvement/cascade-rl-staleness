"""Independent e362 SYNTHETIC exchange and offline checks of archived evidence."""

import calendar
from copy import deepcopy
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import s1
from .formal import check_merge
from .inputs import document, read_object, require

REV = "8c511154dd46286c3f0e39e5850b4dd12f06183f"
WRITER = {
    "s1_source.py": "56717564dbda161aebf09c4fa0d62f8cfb9b3ce82c5e82b6a4112ee2b2994df1",
    "provenance.py": "30380a5f5e3b621eb451ddbfc7fc70196bdacb2ebf7365e0a0bf3e3375bf76fc",
    "qwen3.json": "98e87a43ce0e108eb0d94bb1f14c2fd40ccb230ffe92cef3a394faa69ea56dde",
}
JOB = "987654321"
NAME = "SYNTHETIC-S1"
SAMPLES = {
    "0": "8b566f840d914e3f7d4d48640f6a3fd97d873daf0853ccbff0c9e36a266c2568",
    "3": "0de9a037c40f4a9ade4beb396af7369636dedd4ad4e5f547a51db8e30410b71a",
}
EXCHANGE = "e37a53284e38e963433cc54d0ca07a2e8b967f0634361588d40699d99303423f"
ACCOUNTING = "61d9282cfcd406f621bf43d2b5af6b7db6bc6fda1aa368552d91bb550f4bacbd"
INTEGRITY = "eac0887787ffea08771e20499f3c38ce60025ca4524aa4b3256338fa8ef87f0a"
REPORTED_LOG = "56514ef45984010e3926652b4b9677e300bd65bc73932488ad594708141beb3e"


def blob(path, checksum):
    raw = subprocess.check_output(
        ["git", "--no-replace-objects", "cat-file", "blob", f"{REV}:{path}"],
        cwd=Path(__file__).resolve().parents[1],
    )
    require(sha256(raw).hexdigest() == checksum, f"unexpected {path} bytes")
    return raw


def fingerprint(value):
    raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return sha256(raw).hexdigest()


@cache
def base_fingerprint():
    data = blob("cascade/qwen3.json", WRITER["qwen3.json"])
    return read_object(data.decode("utf-8"), "qwen3.json")["sha256"]


def generated(n, qwen, root="/fixture/runs/SYNTHETIC-S1", model=None):
    """Construct all expected bytes without the producer or its sample JSON."""
    model = model or sha256(b"synthetic model").hexdigest()
    base = fingerprint(qwen)
    identity = dict(
        stage="S1",
        seed=100,
        k=1,
        model_id=base,
        data_sha256="514ba66be50175e3e63adfea2004ff1955628c3d3df4fe6f60dd6f71b42ecb02",
    )
    spec = dict(
        identity,
        batch=8,
        microbatch=2,
        domain="if",
        beta=0.0,
        full=False,
        repeat=False,
        length=2048,
        learning_rate=1e-5,
        warmup_steps=10,
        model_sha256=qwen,
    )
    start = dict(
        identity,
        schema="cascade-execution-v2.1",
        status="incomplete",
        job_id=JOB,
        adapter_root=root,
        steps=96,
        started_ns=10_000_000_000,
        resume=None,
    )
    end = dict(start, status="complete", ended_ns=20_000_000_000)
    adapter = {
        "adapter_config.json": '{"r":64}',
        "adapter_model.safetensors": "fixture",
    }

    def hashes(files):
        return {path: sha256(text.encode()).hexdigest() for path, text in files.items()}

    adapter_id = fingerprint(hashes(adapter))
    cp = dict.fromkeys(
        ("scheduler.pt", "optimizer.pt", "cascade_rollout.pt", "rng_state.pth"),
        "synthetic",
    )
    cp.update(adapter)
    cp["trainer_state.json"] = json.dumps(dict(max_steps=96, global_step=96))
    cp["checkpoint.json"] = json.dumps(
        dict(
            step=96,
            adapter=root + ("\\" if "\\" in root else "/") + "checkpoint-96",
            model_id=base,
            adapter_id=adapter_id,
        )
    )
    rows = [
        f"{JOB}|{80 + i}|REQUEUED|0:0|1970-01-01T00:00:{2 * i:02d}|1970-01-01T00:00:{2 * i + 1:02d}"
        for i in range(n)
    ]
    rows.extend(
        f"{JOB}{suffix}|90|COMPLETED|0:0|1970-01-01T00:00:07|1970-01-01T00:00:21"
        for suffix in ("", ".batch", ".extern")
    )
    files = {
        "run.json": json.dumps(spec),
        "execution.json": json.dumps(end),
        "events.jsonl": json.dumps(start) + "\n" + json.dumps(end) + "\n",
        "s1-terminal.sacct": "\n".join(rows) + "\n",
        **{f"checkpoint-96/{path}": data for path, data in cp.items()},
    }
    log = (
        f"Job {JOB} {NAME} node=mock restarts={n} date\n"
        "Closed 2 vLLM V0 pools with zero outstanding blocks\n"
    )
    checksums = hashes(files)
    source = dict(
        schema="cascade-s1-source-v1",
        run_name=NAME,
        job_id=JOB,
        step=96,
        base_id=base,
        model_id=model,
        adapter_id=adapter_id,
        checkpoint_sha256=fingerprint(hashes(cp)),
        run_sha256=checksums["run.json"],
        execution_sha256=checksums["execution.json"],
        sacct_sha256=checksums["s1-terminal.sacct"],
        log_sha256=sha256(log.encode()).hexdigest(),
        job=dict(job_id=JOB, state="COMPLETED", exit_code="0:0"),
        batch=dict(job_id=JOB + ".batch", state="COMPLETED", exit_code="0:0"),
    )
    frozen = fingerprint(source)
    merge = dict(
        s1_source=source,
        s1_source_id=frozen,
        diagnostic_only=False,
        adapter_sha256=checksums["checkpoint-96/adapter_model.safetensors"],
        model_id=model,
        source_id=base,
        merged_to_reload_max_abs=0,
        repeat_max_abs=0,
    )
    return dict(kind="SYNTHETIC", files=files, log=log, merge=merge, expected_id=frozen)


def load_writer(tmp):
    """Import only the two pure Python files from checked Git blobs."""
    package = tmp / "cascade"
    package.mkdir()
    (package / "__init__.py").touch()
    for name, checksum in WRITER.items():
        (package / name).write_bytes(blob("cascade/" + name, checksum))
    require("cascade" not in sys.modules, "run verification in a fresh process")
    sys.path.insert(0, str(tmp))
    try:
        from cascade import s1_source, provenance
    finally:
        sys.path.pop(0)
    for module in (s1_source, provenance):
        require(Path(module.__file__).parent == package, "unpinned producer import")
    return s1_source


def rejects(call, reason):
    try:
        call()
    except ValueError as exc:
        require(reason in str(exc), f"unexpected rejection: {exc}")
        return True
    raise ValueError(f"expected rejection for {reason}")


def accounting_checks(writer, sample, n):
    raw = sample["files"]["s1-terminal.sacct"].encode()
    blank = raw.replace(b".batch|90|", b".batch||").replace(
        b".extern|90|", b".extern||"
    )
    end = b"00:00:21"

    def both(data, ok, process=(10**10, 2 * 10**10)):
        for func in (
            lambda: writer.terminal(data.decode(), JOB, *process, n),
            lambda: s1.check_allocations(data, JOB, n, process=process),
        ):
            try:
                func()
            except ValueError:
                require(not ok, "valid allocation rejected")
            else:
                require(ok, "invalid allocation admitted")

    both(raw, True)
    both(blank, True)
    for stamp, accepted in ((b"00:00:23", True), (b"00:00:23.000001", False)):
        rows = blank.splitlines(keepends=True)
        rows[-2] = rows[-2].replace(end, stamp)
        both(b"".join(rows), accepted)
    both(blank, True, (7_000_000_000, 21_999_999_999))
    both(blank, False, (7_000_000_000, 22_000_000_000))
    both(blank, False, (6_999_999_999, 20_000_000_000))
    both(raw.replace(b".batch|90|", b".batch|91|"), False)
    both(raw.replace(b".batch|90|COMPLETED", b".batch|90|FAILED"), False)
    return dict(
        blank_step_dbindex="accepted",
        batch_end_plus_2s="accepted",
        batch_end_plus_2000001us="rejected",
        process_end_plus_1s="rejected",
    )


def materialize(folder, sample, pin):
    root = folder / "candidate"
    run = root / "runs" / NAME
    for filename, text in sample["files"].items():
        path = run / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
    log = root / "logs" / f"{JOB}.out"
    log.parent.mkdir()
    log.write_bytes(sample["log"].encode())
    expected = folder / "external-pin.txt"
    expected.write_bytes(pin.encode())
    return s1.S1Files(expected, run, run / "s1-terminal.sacct", log, root)


def seal_and_check(writer, files, merge):
    """Exercise the source writer used by cascade.merge, without loading a model."""
    initial = writer.seal(files.run, None)
    initial["model_id"] = merge["model_id"]
    final = writer.seal(files.run, merge["model_id"])
    require(
        initial == final == merge["s1_source"], "producer and independent seals differ"
    )
    issued = dict(merge, s1_source=final, s1_source_id=writer.content_id(final))
    pin = files.expected.read_text(encoding="ascii").strip()
    with patch.dict(
        os.environ,
        {
            "CASCADE_S1_RUN": str(files.run),
            "CASCADE_S1_SOURCE_ID": pin,
            "CASCADE_S1_SOURCE_ID_FILE": str(files.expected),
        },
    ):
        require(
            writer.verify_source(issued, files.candidate) == pin,
            "producer pin mismatch",
        )
    s1.verify_source(issued, files, (files.candidate,))
    return issued


def check_sample(tmp, writer, n, sample):
    boundaries = accounting_checks(writer, sample, n)
    files = materialize(tmp / "canonical", sample, SAMPLES[str(n)])
    s1.verify_source(sample["merge"], files, (files.candidate,))
    rejects(lambda: check_merge(sample["merge"], s1_files=files), "SYNTHETIC")
    # seal requires the original absolute path. Generate a second, local fixture
    # and independent pin. Never rewrite the canonical example or an actual run.
    folder = tmp / "local"
    local = generated(
        n, base_fingerprint(), str((folder / "candidate" / "runs" / NAME).resolve())
    )
    files = materialize(folder, local, local["expected_id"])
    issued = seal_and_check(writer, files, local["merge"])
    rejects(lambda: check_merge(issued, s1_files=files), "SYNTHETIC")
    return dict(
        canonical_id=sample["expected_id"],
        files=len(sample["files"]),
        boundaries=boundaries,
        writer_matches_local_oracle=True,
        published_fixture_eligible=False,
    )


def check_failed(writer):
    raw = blob("docs/g0/76343-terminal.psv", ACCOUNTING)
    record = read_object(
        blob("docs/g0/76343-integrity.json", INTEGRITY).decode(), "integrity"
    )
    require(
        len(raw) == 490
        and record["source_job"] == 76343
        and record["purpose"] == "FAILED_DIAGNOSTIC_ONLY"
        and record["hashes"]["76343.out"] == REPORTED_LOG,
        "failed source metadata mismatch",
    )
    parents, steps = s1.accounting_rows(raw, "76343")
    batch = [row for jid, row in steps if jid == "76343.batch"]
    require(
        [p.state for p in parents] == ["REQUEUED"] * 3 + ["FAILED"]
        and len(batch) == 1
        and batch[0].state == "FAILED"
        and batch[0].exit_code == parents[-1].exit_code == "1:0"
        and parents[-1].contains(batch[0]),
        "unexpected terminal history",
    )
    # A probe window inside the failed allocation isolates the terminal test.
    # These are parser arguments only, not observations of execution timestamps.
    probe = calendar.timegm(parents[-1].start.timetuple()) * 10**9
    for job in ("76343", JOB):
        # Probe a relabelled copy as well. Never change the archived bytes.
        data = raw.replace(b"76343", job.encode("ascii"))
        rejects(lambda: s1.check_allocations(data, job, 3), "final S1 job")
        rejects(
            lambda: writer.terminal(data.decode(), job, probe, probe + 1, 3),
            "completed parent",
        )
    return dict(
        kind="FAILED_DIAGNOSTIC_ONLY",
        job="76343",
        accounting_bytes=len(raw),
        accounting_sha256=sha256(raw).hexdigest(),
        parent="FAILED 1:0",
        batch="FAILED 1:0",
        rejected_by_both=True,
        relabelled_failed_history_rejected=True,
        reported_log_sha256=record["hashes"]["76343.out"],
        log_bytes_verified=False,
    )


def formal_round_trip(writer, n):
    """Exercise the unmodified formal API on disposable test inputs only."""
    from .e0 import convert
    from .records import read
    from .report import analyze
    from .test_e0 import write
    from .test_formal import bind_downstream
    from .test_s1 import SyntheticSourceIsolation, REQUEUES, EXTERN

    case = SyntheticSourceIsolation()
    try:
        case.setUp()
        files = case.files
        if n:
            files.sacct.write_bytes(
                b"\n".join((EXTERN, *reversed(REQUEUES)))
                + b"\n"
                + files.sacct.read_bytes()
            )
            files.log.write_bytes(
                files.log.read_bytes().replace(b"restarts=0", b"restarts=3")
            )
        source = case.merge["s1_source"]
        source.update(
            log_sha256=sha256(files.log.read_bytes()).hexdigest(),
            sacct_sha256=sha256(files.sacct.read_bytes()).hexdigest(),
        )
        # The independently constructed test pin precedes the fixed writer.
        pin = fingerprint(source)
        files.expected.write_bytes(pin.encode())
        bind_downstream(case.root, pin)
        issued = seal_and_check(writer, files, case.merge)
        write(case.moved, issued)
        export = convert(case.path, s1_files=files)
        parsed = read(export, s1_files=files)
        report = analyze(export, s1_files=files)
        point = export["runs"][0]["evals"][0]
        require(
            export["merge"]["s1_source_id"] == report["merge"]["s1_source_id"] == pin
            and export["kl_reference"]["s1_source_id"]
            == export["runs"][0]["s1_source_id"]
            == pin
            and parsed["I1", 4, 5]["s1_source_id"] == report["s1_source_id"] == pin
            and all(
                p[k]["s1_source_id"] == pin
                for p in (export["s1"], point)
                for k in ("eval_evidence", "kl_evidence")
            )
            and export["s1"]["eval_evidence"]["panel_scope"] == "full"
            and point["eval_evidence"]["panel_scope"] == "core"
            and parsed["I1", 4, 5]["failed"]
            and report["H1"]["status"] == "unavailable",
            "wrong formal test join",
        )
        rejects(lambda: read(export), "independent S1")
        other = SAMPLES["3" if n == 0 else "0"]
        for obj in (
            export["kl_reference"],
            export["runs"][0],
            point["eval_evidence"],
            point["kl_evidence"],
        ):
            obj["s1_source_id"] = other
            rejects(lambda: analyze(export, s1_files=files), "S1 source")
            obj["s1_source_id"] = pin
        # Recompute a plausible replacement. The original pin must still win.
        forged = deepcopy(issued)
        forged["s1_source"]["run_name"] = "renamed"
        forged["s1_source_id"] = fingerprint(forged["s1_source"])
        write(case.moved, forged)
        rejects(lambda: convert(case.path, s1_files=files), "unexpected frozen")
        rejects(
            lambda: read(dict(export, merge=forged), s1_files=files),
            "unexpected frozen",
        )
        with patch.dict(
            os.environ,
            {
                "CASCADE_S1_RUN": str(files.run),
                "CASCADE_S1_SOURCE_ID": pin,
                "CASCADE_S1_SOURCE_ID_FILE": str(files.expected),
            },
        ):
            rejects(
                lambda: writer.verify_source(forged, files.candidate),
                "independent source ID",
            )
        # Even a new local checksum cannot make a diagnostic run eligible.
        event = document(files.run / "execution.json")
        event["job_id"] = "76343"
        write(files.run / "execution.json", event)
        rejects(lambda: writer.seal(files.run, issued["model_id"]), "job identity")
        bad = deepcopy(issued)
        bad["s1_source"].update(
            job_id="76343",
            execution_sha256=sha256(
                (files.run / "execution.json").read_bytes()
            ).hexdigest(),
        )
        bad["s1_source"]["job"]["job_id"] = "76343"
        bad["s1_source"]["batch"]["job_id"] = "76343.batch"
        bad["s1_source_id"] = fingerprint(bad["s1_source"])
        files.expected.write_bytes(bad["s1_source_id"].encode())
        rejects(lambda: read(dict(export, merge=bad), s1_files=files), "ineligible")
        return dict(
            kind="SYNTHETIC",
            requeues=n,
            producer_seal=True,
            convert=True,
            read=True,
            simulated_downstream_panels=["full", "core"],
            downstream_substitution_rejected=True,
            rehashed_substitution_rejected=True,
            failed_job_rejected=True,
            matched_inference=report["H1"]["status"],
        )
    finally:
        case.doCleanups()


def verify():
    generated_cases = {key: generated(int(key), base_fingerprint()) for key in SAMPLES}
    require(
        {k: d["expected_id"] for k, d in generated_cases.items()} == SAMPLES,
        "oracle mismatch",
    )
    supplied = read_object(
        blob("docs/g0/SYNTHETIC-e362.json", EXCHANGE).decode(), "exchange"
    )
    require(
        fingerprint(supplied) == fingerprint(generated_cases),
        "different exchange bytes or fields",
    )
    with TemporaryDirectory(prefix="SYNTHETIC-source-") as folder:
        tmp = Path(folder)
        writer = load_writer(tmp)
        examples = {
            key: check_sample(tmp / key, writer, int(key), supplied[key])
            for key in SAMPLES
        }
        failed = check_failed(writer)
        joins = [formal_round_trip(writer, int(key)) for key in SAMPLES]
        return dict(
            kind="SYNTHETIC",
            revision=REV,
            exchange_sha256=EXCHANGE,
            examples=examples,
            failed_archive=failed,
            disposable_formal_checks=joins,
        )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
