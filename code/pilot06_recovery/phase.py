"""Isolated formal bank / KL worker. Same locked registration and exact KL estimator."""

import os
from pathlib import Path
import sys
from time import time_ns
from types import SimpleNamespace
from cascade import continuity as c, kl, kl_contract
from cascade.provenance import file_sha256
from pilot06.inputs import gpu, offline, require, runtime
from pilot06.workflow import verify_phase
from pilot06.scoring import DOMAINS, adapter
from .reference import build_bank, verify_bank
from . import PROTOCOL, SOURCE


def run_kl(root, dest, b):
    bank = root / "bank"
    ref = verify_bank(root, bank, b)
    args = SimpleNamespace(
        reference_dir=bank / "samples",
        current_adapter=adapter(root, b),
        output_dir=dest / "kl",
        domains=DOMAINS,
        step=b["step"],
        formal=False,
        device="cuda",
        logit_chunk_size=128,
        if_savings=None,
    )
    result = kl.score_checkpoint(args)
    require(result["adapter_id"] == b["adapter_id"], "Different KL adapter")
    kl_contract.require_domains(result["metrics"])
    for name, value in result["metrics"].items():
        require(
            value["n_responses"] == 1024 and value["n_active_tokens"] > 0,
            "Incomplete KL",
        )
        if not b["step"]:
            require(value["forward_kl_nats_sum"] == 0, "Nonzero S1 self-KL")
        value.update(
            domain=name,
            s1_source_id=b["s1_source_id"],
            bank_id=ref["domain_banks"][name]["bank_id"],
        )
    result.update(b)
    result.update(
        scope="dual",
        traces_sha256=file_sha256(dest / "kl/traces.jsonl"),
        bank_reference_sha256=file_sha256(bank / "reference.json"),
    )
    c.publish(dest / "kl.json", result)


def run(root, relative, phase, plan, lock_fd):
    import fcntl

    fd = int(lock_fd)
    require(
        os.path.samestat(os.fstat(fd), (root / ".pilot06.lock").stat()),
        "Missing parent campaign lock",
    )
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(fd, False)
    offline(root)
    path = root / relative
    require(
        path.is_dir()
        and path.resolve().is_relative_to(root.resolve())
        and path.resolve() == path
        and path.relative_to(root).as_posix() == relative,
        "Wrong phase directory",
    )
    evidence = root / "evidence" / relative
    registration = c.read(evidence / "registration.json")
    require(
        c.identity(registration) == plan
        and registration["path"] == relative
        and phase in registration["phases"]
        and not (path / "terminal.json").exists(),
        "Unregistered or repeated phase",
    )
    b = registration["binding"]
    verify_phase(root, relative, b, registration["phases"])
    receipt = dict(
        attempt_id=b["attempt_id"],
        registration_id=plan,
        pid=os.getpid(),
        parent_pid=os.getppid(),
        started_ns=time_ns(),
        environment=runtime(),
        phase=phase,
    )
    c.publish(
        evidence / ("process.json" if phase == "train" else phase + ".json"), receipt
    )
    c.publish(evidence / (phase + "-device.json"), gpu())
    require(
        phase in ("bank", "kl")
        and b["kind"] == "EXPERIMENT"
        and b["protocol_id"] == PROTOCOL
        and b["s1_source_id"] == SOURCE,
        "e532 phases only",
    )
    {"bank": build_bank, "kl": run_kl}[phase](root, path, b)


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
