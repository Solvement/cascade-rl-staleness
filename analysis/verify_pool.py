"""Verify only the two de-identified e352 exchange files. No model or dataset I/O."""

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import time_ns

from . import pool
from .design import validate_protocol
from .inputs import read_object, require, document
from .synthetic import synthetic_plan

SAMPLE_ID = "dc06cf29a5235037cc169c6f96ad190fad4beecf6cf41fd62a92b12a756770a4"
REV = "19a5da4564693633051d0b87954aeb9e4be8e62d"
WRITER = {
    "protocol.py": "84993443663dec2fbdb541e8031bac4c8531a84370d2d1c5a236272f38d2a45b",
    "provenance.py": "6aca563bb26c0fb15c1b7dc8ee03f5994f54b5e4894b976825cb6407c68544f4",
    "math_pool.py": "e3d1ef4d5e6c93d7f80573d447aaf589cd5c5aee60a23a663fcb3fe880aa9d49",
    "qwen3.json": "98e87a43ce0e108eb0d94bb1f14c2fd40ccb230ffe92cef3a394faa69ea56dde",
}
EXPECTED_FILE = "1367fb75d3d2e6ad9c72411ad0eb90aa5b743ee1ef6af1b0d0811ed5e24e7ad4"
DESCRIPTOR_ID = "9d6409dfbd0ea77bc15a4ac7079a97fae4eed0f0c5c7b992dacd6a0282fdd334"
LENGTHS = {**dict.fromkeys(range(1, 6), 1152), 101: 384, 102: 384, 42: 128}


def check_expected(expected):
    pool.check_pool(expected.get("math_pool"), expected)
    require(
        expected.get("kind") == "EXPECTED_ONLY"
        and expected.get("complete_prompts") == 1920,
        "invalid expected-only envelope",
    )
    indices = expected.get("indices")
    require(
        isinstance(indices, dict) and set(indices) == set(map(str, LENGTHS)),
        "wrong expected seeds",
    )
    hashes = {}
    for seed, count in LENGTHS.items():
        ids = indices[str(seed)]
        require(
            isinstance(ids, list)
            and all(type(i) is int for i in ids)
            and tuple(ids) == pool.permutation(seed)[:count],
            "wrong expected prompt order",
        )
        hashes[str(seed)] = pool.digest(ids)
    require(hashes == expected.get("order_sha256"), "wrong expected order digest")
    overlaps = {
        f"{a}/{b}": len(set(indices[a]) & set(indices[b]))
        for a, b in combinations(sorted(indices), 2)
    }
    require(
        pool.digest(overlaps) == pool.digest(expected.get("intersections")),
        "wrong expected intersections",
    )
    return overlaps


def blob(path, checksum):
    data = subprocess.check_output(
        ["git", "--no-replace-objects", "cat-file", "blob", f"{REV}:{path}"],
        cwd=Path(__file__).resolve().parents[1],
    )
    require(sha256(data).hexdigest() == checksum, f"{path} byte digest mismatch")
    return data


def writer_check(directory, sample, plan):
    package = directory / "cascade"
    package.mkdir()
    (package / "__init__.py").touch()
    for filename, checksum in WRITER.items():
        (package / filename).write_bytes(blob("cascade/" + filename, checksum))
    sys.path.insert(0, str(directory))
    try:
        from cascade import protocol, math_pool, provenance
    finally:
        sys.path.pop(0)
    for module in (protocol, math_pool, provenance):
        require(Path(module.__file__).parent == package, "unpinned producer import")
    pool.check_pool(math_pool.descriptor())
    path = directory / "SYNTHETIC-fresh.json"
    before = time_ns()
    new_id = protocol.freeze_balanced(
        path,
        synthetic=True,
        **{
            k: sample[k]
            for k in (
                "stage1_id",
                "batch",
                "shared_lr",
                "budget_ok",
                "p1",
                "if_cadence",
            )
        },
    )
    fresh = document(path)
    clock = fresh["frozen_at_ns"]
    require(
        before <= clock <= time_ns()
        and fresh == dict(sample, frozen_at_ns=clock)
        and sha256(path.read_bytes()).hexdigest() == new_id != SAMPLE_ID,
        "producer freeze drift",
    )
    validate_protocol(dict(plan, frozen_at_ns=clock), fresh, new_id, kind="SYNTHETIC")


def verify(directory):
    def load(filename, checksum):
        return read_object(
            blob("docs/g0/" + filename, checksum).decode("utf-8"), filename
        )

    metadata = load(
        "76348-draws.json",
        "b9ffb244df63095b607f9718c57d2f8d403971091c251a398e6695a08780d282",
    )
    require(
        metadata["hashes"]["filtered"] == pool.POOL["pool_sha256"]
        and metadata["hashes"]["filtered.decisions"] == pool.POOL["filter_sha256"]
        and metadata["draws"] == 4 * metadata["input_count"] == 27788
        and metadata["pass_counts"]
        == {"0": 1214, "1": 552, "2": 566, "3": 804, "4": 3811}
        and sum(metadata["pass_counts"][str(i)] for i in (1, 2, 3)) == pool.N
        and metadata["meets_count_gate"] is False
        and metadata["kept"] == pool.N,
        "pool metadata disagrees with 76348 summary",
    )
    sample = load("SYNTHETIC-e352.json", SAMPLE_ID)
    require(
        sample.get("kind") == "SYNTHETIC"
        and pool.digest(sample) == SAMPLE_ID
        and pool.digest(sample.get("math_pool")) == DESCRIPTOR_ID,
        "invalid synthetic protocol",
    )
    plan = synthetic_plan(sample["stage1_id"], "balanced")
    plan["frozen_at_ns"] = sample["frozen_at_ns"]
    validate_protocol(plan, sample, SAMPLE_ID, kind="SYNTHETIC")
    try:
        validate_protocol(plan, sample, SAMPLE_ID, kind="EXPERIMENT")
    except ValueError as exc:
        require("protocol kind" in str(exc), "wrong relabel rejection")
    else:
        raise ValueError("SYNTHETIC freeze accepted as experimental")
    expected = load("EXPECTED-e352.json", EXPECTED_FILE)
    overlaps = check_expected(expected)
    writer_check(directory, sample, plan)
    return dict(
        kind="EXPECTED_ONLY",
        revision=REV,
        fresh_synthetic_writer_verified=True,
        math_pool=pool.POOL,
        descriptor_sha256=pool.digest(sample["math_pool"]),
        synthetic_protocol_id=SAMPLE_ID,
        expected_file_sha256=EXPECTED_FILE,
        formal_relabel_rejected=True,
        nominal=pool.N,
        complete_prompts=pool.USABLE,
        order_sha256=expected["order_sha256"],
        expected_intersections=overlaps,
        unverified_file_bytes=[
            "math_filtered.decisions.jsonl",
            "math_filtered.jsonl",
            "math_filtered.summary.json",
            "math_train.jsonl",
        ],
    )


if __name__ == "__main__":
    with TemporaryDirectory(prefix="SYNTHETIC-e352-") as tmp:
        print(json.dumps(verify(Path(tmp)), indent=2))
