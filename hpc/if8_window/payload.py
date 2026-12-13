"""One trace consumer shared by the recording and restricted container driver."""
from contextlib import closing
import json
import os
from pathlib import Path
from time import perf_counter_ns

from .package import verify_tree
from .policy import require
from .watch import OUTPUTS, Watch
from . import telemetry


def exercise(backend, host, code, report, out):
    """Exercise the same handoffs as the frozen child in an isolated local test."""
    require(backend.simulated is True and report["tar_sha256"] == host.w.package_sha, "No live backend")
    return _drive(backend, host, code, report, out)


def _drive(backend, host, code, report, out):
    require(report["tar_sha256"] == host.w.package_sha, "Wrong archive")

    def gate(stage):
        # Extra synchronous checks in the child. Never advance or reset the host watchdog.
        probe = Watch(host.w, host.job, host.store, host.now)
        probe.inspect()
        if stage is not None:
            backend.enter(stage)
            probe.inspect()

    gate(None)
    verify_tree(code, report)
    out = Path(out)
    out.mkdir(exist_ok=False)
    gate("container")
    backend.container()
    gate("cuda")
    backend.probe()
    gate("preflight")
    batch = backend.batch
    model = batch.preflight()
    command = batch.command(out, model)
    trace = batch.Trace(out)
    backend.trace, backend.model = trace, model
    gate("training")
    require(batch.CAP_MIB == telemetry.CAP, "Device cap drift")
    coverage = telemetry.Coverage(perf_counter_ns())
    with (out / telemetry.LOG).open("x", encoding="ascii", newline="\n") as stream, \
            closing(backend.training(command)) as events:
        for event in events:
            gate(None)
            trace.update()
            if type(event) is telemetry.Observation:
                event = telemetry.Reading(event.seq, event.monotonic_ns, len(trace.metrics), event.used_mib)
            telemetry.append(stream, event)
            coverage.add(event, len(trace.metrics))
            require(event.monotonic_ns <= perf_counter_ns(), "Future reading")
    trace.update(final=True)
    device = coverage.finish(perf_counter_ns())
    telemetry.audit(trace.samples, trace.metrics)
    gate("checkpoint")
    require(len(trace.samples) == 512 and len(trace.metrics) == 8, "Missing updates")
    batch.seal(out, trace, coverage.peak)
    gate(None)
    staged, draft = out / "staged-draft.json", out / "draft.json"
    require(staged.is_file() and not staged.is_symlink() and not (out / "if8.json").exists(),
            "Expected a staged diagnostic only")
    data = json.loads(staged.read_bytes())
    require(data["job_id"] == host.job.jid and data["diagnostic_only"] is True
            and data["steps"] == 8 and data["distinct_samples"] == 512, "Foreign draft")
    telemetry.replay(out, device, data)
    hashes = {name: batch.file_sha256(staged if name == "draft.json" else out / name)
              for name in OUTPUTS}
    gate(None)
    # Atomic no-clobber publication, even on POSIX where rename can replace a file.
    os.link(staged, draft)
    try:
        gate(None)
        require(staged.samefile(draft) and batch.file_sha256(draft) == hashes["draft.json"],
                "Draft changed during publication")
        staged.unlink()
        result = dict(verified=True, steps=len(trace.metrics), samples=len(trace.samples),
                      package=report["tar_sha256"], hashes=hashes, device=device)
        gate("sealed")
        return result
    except BaseException:
        draft.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    raise SystemExit("DENIED: no live backend")
