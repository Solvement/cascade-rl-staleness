"""Check the new native freeze and bind its own S1. No access to an old run."""

from pathlib import Path
import re
from pilot06_fresh import OLD_PLAN, OLD_SOURCE
from pilot06_fresh.criteria import check, identity
from . import MODELS

HERE = Path(__file__).resolve().parent
STUDY = Path("/workspace/pilot-0.6B/results")
DEVICES = (
    "S1/train",
    "I1-k4-s1/train",
    "I1-k1-s1/train",
    "eval/panel",
    "eval/bank",
    "eval/kl",
)


def verify_plan(old, p):
    def valid(obj):
        body = dict(obj)
        return body.pop("protocol_id") == identity(body)

    check(
        valid(old) and old["protocol_id"] == OLD_PLAN and valid(p),
        "different plan or digest",
    )
    n = p["pairs"]
    check(
        type(n) is int
        and n in (2, 3)
        and type(p["frozen_at_ns"]) is int
        and p["frozen_at_ns"] > old["frozen_at_ns"],
        "invalid new selection",
    )
    smoke = p["smoke"]
    check(
        smoke.keys() == old["smoke"].keys()
        and len(set(smoke.values())) == 4
        and all(re.fullmatch("[0-9a-f]{64}", x) for x in smoke.values())
        and not set(smoke.values()).intersection(old["smoke"].values()),
        "timing must be new",
    )
    expected = dict(
        old,
        smoke=smoke,
        frozen_at_ns=p["frozen_at_ns"],
        protocol_id=p["protocol_id"],
        pairs=n,
        seeds=list(range(1, n + 1)),
        execution_order=old["execution_order"][: 2 * n],
    )
    if "schedule" in p:
        check(n == 2 and p["schedule"] == "sparse", "invalid sparse grid")
        expected.update(schedule="sparse", eval_steps=[0, 16, 144])
    check(identity(expected) == identity(p), "change outside e535c selection")


def lineage(p, device):
    check(device in [x[0] for x in MODELS.values()], "unsupported checked card")
    return dict(
        amendment="e535c",
        original_protocol_id=OLD_PLAN,
        protocol_id=p["protocol_id"],
        imported_timing_only=False,
        old_formal_work_imported=False,
        kl_context=8192,
        max_new_tokens=2048,
        gpu=device,
        smoke=p["smoke"],
    )


def checked(root):
    from cascade import continuity as c
    from pilot06 import workflow as w
    from pilot06.inputs import gpu

    p = w.protocol(root, w.check(root))
    verify_plan(c.read(HERE / "original.json"), p)
    device = gpu()
    for name in DEVICES:
        check(
            c.read(root / "evidence/smoke" / (name + "-device.json")) == device,
            "device changed",
        )
    w.complete(root / "eval/base/000", p["protocol_id"])
    s = w.source(root, p["protocol_id"])
    check(s["s1_source_id"] != OLD_SOURCE, "old S1 forbidden")
    return dict(
        lineage(p, device["name"]),
        s1_source_id=s["s1_source_id"],
        weights_sha256=s["model_sha256"]["model.safetensors"],
    )


def bind():
    import os
    import fcntl
    from cascade import continuity as c
    from pilot06.inputs import offline

    os.umask(0o077)
    check(STUDY.resolve(strict=True) == STUDY, "wrong volume")
    with (STUDY / ".pilot06.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline(STUDY)
        check(
            not (STUDY / "bank").exists() and not (STUDY / "eval/S1").exists(),
            "already used",
        )
        c.publish(STUDY / "evidence/e535-source.json", checked(STUDY))


if __name__ == "__main__":
    bind()
