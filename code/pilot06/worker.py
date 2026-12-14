"""Internal fresh interpreter per phase, so that interpreter teardown counts."""
import os
from pathlib import Path
import sys
from time import time_ns

from cascade import continuity as c
from . import scoring, training
from .inputs import gpu, offline, require, runtime
from .workflow import verify_phase


def run(root, relative, phase, plan, lock_fd):
    import fcntl
    fd = int(lock_fd)
    require(os.path.samestat(os.fstat(fd), (root/".pilot06.lock").stat()), "Missing parent campaign lock")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(fd, False)
    offline(root)
    path = root/relative
    require(path.is_dir() and path.resolve().is_relative_to(root.resolve())
            and path.resolve() == path and path.relative_to(root).as_posix() == relative, "Wrong phase directory")
    evidence = root/"evidence"/relative
    registration = c.read(evidence/"registration.json")
    require(c.identity(registration) == plan and registration["path"] == relative
            and phase in registration["phases"] and not (path/"terminal.json").exists(),
            "Unregistered or repeated phase")
    b = registration["binding"]
    verify_phase(root, relative, b, registration["phases"])
    receipt = dict(attempt_id=b["attempt_id"], registration_id=plan, pid=os.getpid(),
                   parent_pid=os.getppid(), started_ns=time_ns(), environment=runtime(), phase=phase)
    c.publish(evidence/("process.json" if phase == "train" else phase+".json"), receipt)
    c.publish(evidence/(phase+"-device.json"), gpu())
    if phase == "train":
        training.train(root, path, evidence, b)
    else:
        fn = {"merge": training.merge, "panel": scoring.run_panel, "bank": scoring.build_bank,
              "kl": scoring.run_kl, "probe": scoring.probe}[phase]
        fn(root, path, b)


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
