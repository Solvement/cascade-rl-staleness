"""New Pod only. Import the timing archive and attest a new, independent merge."""

from pathlib import Path, PurePosixPath
import json
import os
import shutil
import sys
import tarfile
from . import INPUTS, OLD_SOURCE, OLD_PLAN, TIMING, TIMING_SIZE
from .criteria import check, verify_refreeze

STUDY = Path("/workspace/pilot-0.6B/results")
HERE = Path(__file__).resolve().parent
TIMING_TAR = Path("/opt/pilot-0.6B/history.tar.gz")


def import_history(root, archive):
    from cascade.provenance import file_sha256

    check(
        archive.stat().st_size == TIMING_SIZE and file_sha256(archive) == TIMING,
        "unknown timing archive",
    )
    check(file_sha256(root / "inputs.json") == INPUTS, "mismatched new inputs")
    for name in (
        "smoke",
        "evidence",
        "runs",
        "merged",
        "bank",
        "eval",
        "probe",
        "protocol.json",
    ):
        check(
            not (root / name).exists() and not (root / name).is_symlink(),
            "new campaign only",
        )
    seen = set()
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf:
            path = PurePosixPath(member.name)
            check(
                member.isfile()
                and not path.is_absolute()
                and ".." not in path.parts
                and member.name == path.as_posix()
                and path not in seen,
                "unexpected timing member",
            )
            seen.add(path)
            if member.name == "inputs.json":
                with tf.extractfile(member) as stream:
                    check(
                        stream.read() == (root / "inputs.json").read_bytes(),
                        "different inputs",
                    )
                continue
            check(
                path.parts[0] == "smoke" or path.parts[:2] == ("evidence", "smoke"),
                "formal artifacts cannot be imported",
            )
            target = root.joinpath(*path.parts)
            check(target.resolve() == target, "indirect path")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, 2**20)
            check(target.stat().st_size == member.size, "short member")
    check(len(seen) == 145 and PurePosixPath("inputs.json") in seen, "timing inventory")


def lineage(plan):
    return dict(
        amendment="e533e",
        original_protocol_id=OLD_PLAN,
        protocol_id=plan["protocol_id"],
        imported_timing_only=TIMING,
        old_formal_work_imported=False,
        kl_context=8192,
        max_new_tokens=2048,
    )


def bind(root, info):
    from pilot06 import workflow as w
    from cascade import continuity as c

    old = c.read(HERE / "original.json")
    new = w.protocol(root, info)
    verify_refreeze(old, new)
    check(c.read(root / "evidence/e533.json") == lineage(new), "wrong timing ancestry")
    check(
        not (root / "bank").exists() and not (root / "eval/S1").exists(),
        "later work present",
    )
    w.complete(root / "eval/base/000", new["protocol_id"])
    source = w.source(root, new["protocol_id"])
    check(source["s1_source_id"] != OLD_SOURCE, "never use abandoned S1")
    receipt = dict(
        lineage(new),
        s1_source_id=source["s1_source_id"],
        weights_sha256=source["model_sha256"]["model.safetensors"],
    )
    c.publish(root / "evidence/e533-source.json", receipt)
    return receipt


def main(action):
    import fcntl
    from pilot06 import workflow as w
    from pilot06.inputs import offline
    from cascade import continuity as c

    os.umask(0o077)
    root = STUDY.resolve(strict=True)
    check(root == STUDY, "wrong volume")
    with (root / ".pilot06.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline(root)
        info = w.check(root)
        if action == "bind":
            return bind(root, info)
        check(action == "import-timing", "unknown action")
        import_history(root, TIMING_TAR)
        plan = w.freeze(root, info, 3, "full")
        verify_refreeze(c.read(HERE / "original.json"), plan)
        c.publish(root / "evidence/e533.json", lineage(plan))
        return lineage(plan)


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    print(json.dumps(main(action), sort_keys=True))
