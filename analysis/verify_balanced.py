"""SYNTHETIC CPU round trips against the pinned E0 freeze and pure Python writer."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import time_ns

from .e0 import convert
from .inputs import document, records, require
from .records import read, run_id
from .report import analyze
from .test_e0 import lines, write
from .test_formal import SyntheticFormal

REV = "8bb91201db28af5783eaafeb9a6e6caa647a71df"
SAMPLE_ID = "29fb7c1bbe74f6acdb39619f01a76b5425f400e145f43d5bf5870b5a59a40d0c"
WRITER = {
    "protocol.py": "dbbb8b38b6a34ec331a44869f091c74dba53713baa4ff7ddb0c653a855e05872",
    "provenance.py": "6aca563bb26c0fb15c1b7dc8ee03f5994f54b5e4894b976825cb6407c68544f4",
    "qwen3.json": "98e87a43ce0e108eb0d94bb1f14c2fd40ccb230ffe92cef3a394faa69ea56dde",
}
CELLS = [("I1", k, s) for k in (2, 4) for s in (4, 5)] + [
    (stage, 8, seed) for stage in ("R", "I2") for seed in (1, 2)
]


def blob(name, expected):
    payload = subprocess.check_output(
        ["git", "--no-replace-objects", "cat-file", "blob", f"{REV}:{name}"],
        cwd=Path(__file__).resolve().parents[1],
    )
    require(sha256(payload).hexdigest() == expected, f"source drift at {name}")
    return payload


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def round_trip(path, digest, cell):
    fixture = SyntheticFormal()
    try:
        fixture.setUp()
        base, config, _ = fixture.balanced_case(*cell)
        spec = document(fixture.path)
        freeze = document(path)
        clock = freeze["frozen_at_ns"]
        spec["plan"]["frozen_at_ns"] = clock
        spec.update(protocol=path.name, protocol_id=digest)
        (fixture.root / path.name).write_bytes(path.read_bytes())
        write(fixture.path, spec)
        write(base / "run.json", dict(config, protocol_id=digest))
        # Simulate a failed attempt strictly after the untouched producer timestamp.
        events = list(records(base / "events.jsonl"))
        for event in events:
            event["started_ns"] = clock + 1
            if "ended_ns" in event:
                event["ended_ns"] = clock + 2
        lines(base / "events.jsonl", events)
        write(base / "execution.json", events[-1])
        doc = convert(fixture.path)
        result = analyze(doc)
        require(
            doc["stage2_protocol"] == freeze
            and doc["runs"][0]["protocol_id"] == result["protocol_id"] == digest
            and result["plan"]["frozen_at_ns"] == clock
            and result["kind"] == "SYNTHETIC"
            and len(doc["missing_arms"]) == 23
            and run_id(*cell) in result[cell[0]]["completion"]["failed"]
            and len(result["I1"]["planned_ids"]) == 20
            and result["H2_comparison"]["status"] == "unavailable",
            f"incorrect round trip for {cell}",
        )
        write(fixture.path, dict(spec, kind="EXPERIMENT"))
        for reader, arg in (
            (convert, fixture.path),
            (read, dict(doc, kind="EXPERIMENT")),
        ):
            try:
                reader(arg)
            except ValueError as exc:
                require("protocol kind" in str(exc), "rejected for the wrong reason")
            else:
                raise ValueError("accepted a SYNTHETIC freeze as formal")
    finally:
        fixture.doCleanups()


def verify(folder):
    sample = folder / "SYNTHETIC-protocol.json"
    sample.write_bytes(blob("docs/g0/" + sample.name, SAMPLE_ID))
    p = document(sample)
    digest = sha256(canonical(p)).hexdigest()
    require(
        digest == SAMPLE_ID and p["kind"] == "SYNTHETIC" and "protocol_id" not in p,
        "incorrect canonical sample ID or kind",
    )
    package = folder / "cascade"
    package.mkdir()
    (package / "__init__.py").touch()
    for name, expected in WRITER.items():
        (package / name).write_bytes(blob("cascade/" + name, expected))
    sys.path.insert(0, str(folder))
    try:
        from cascade import protocol, provenance
    finally:
        sys.path.pop(0)
    for module in (protocol, provenance):
        require(Path(module.__file__).parent == package, "unpinned writer import")
    fresh = folder / "SYNTHETIC-fresh.json"
    start = time_ns()
    new_id = protocol.freeze_balanced(
        fresh,
        synthetic=True,
        **{
            key: p[key]
            for key in (
                "stage1_id",
                "batch",
                "shared_lr",
                "budget_ok",
                "if_cadence",
                "p1",
            )
        },
    )
    new = document(fresh)
    require(
        start <= new["frozen_at_ns"] <= time_ns()
        and new == dict(p, frozen_at_ns=new["frozen_at_ns"])
        and sha256(canonical(new)).hexdigest() == new_id != digest,
        "writer drift or missing clock binding",
    )
    for path, expected in ((sample, digest), (fresh, new_id)):
        for cell in CELLS:
            round_trip(path, expected, cell)
    return {
        "kind": "SYNTHETIC",
        "revision": REV,
        "sample_id": digest,
        "sample_frozen_at_ns": p["frozen_at_ns"],
        "p1_sha256": sha256(canonical(p["p1"])).hexdigest(),
        "fresh_clock_and_id_verified": True,
        "failed_cells_per_freeze": [run_id(*cell) for cell in CELLS],
        "formal_relabel_rejected": True,
        "H2_comparison": "unavailable",
    }


if __name__ == "__main__":
    with TemporaryDirectory(prefix="SYNTHETIC-freeze-") as tmp:
        print(json.dumps(verify(Path(tmp))))
