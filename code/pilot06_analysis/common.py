"""Strict JSON and identity joins for pilot archives."""

from hashlib import sha256
import json
import math
import re
from time import time_ns


PILOT = "pilot-0.6B"
STEPS = tuple(range(0, 145, 16))
SPARSE_STEPS = (0, 16, 144)
DEVICE_GIB = {
    "NVIDIA RTX A5000": (22, 24),
    "NVIDIA GeForce RTX 3090": (22, 24),
    "NVIDIA A40": (42, 48),
    "NVIDIA L40S": (42, 48),
    "NVIDIA A100-SXM4-80GB": (75, 80),
    "NVIDIA A100 80GB PCIe": (75, 80),
    "NVIDIA A100-PCIE-80GB": (75, 80),
}
BASE = "052d8c0b8c31f61d79bcbbcca49c85414118746986773d57fb6a56f58e5a0c09"
E456 = "b26d74877a48553f7c7d5f1e91a23e14cfac3d633f1e38218e4f29720375f497"
PANEL = "0e6b224a828923e7cbfadf865d8c1a85281f6a54db1324109a14878fda555602"
RECIPE = dict(
    repeat=False,
    batch=8,
    microbatch=2,
    length=2048,
    prompt_length=1024,
    beta=0.0,
    full=False,
    learning_rate=1e-5,
    vllm_memory=0.30,
    save_steps=8,
)
POOL = dict(
    revision="e352",
    eligible_count=1922,
    batch_prompts=8,
    filter_sha256="a59eb60951f9d9151c2437c99247e3d7b1d9162bfc1dc4a8e8ccea0852556e8a",
    pool_sha256="e607fd8dd450dd38d1a40609bee8603bc455e9e61010f616e2cc8bd92e906351",
)


class Invalid(ValueError):
    pass


def check(ok, reason):
    if not ok:
        raise Invalid(reason)


def canonical(value, *, ascii=True):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=ascii,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def digest(value, *, ascii=True):
    return sha256(canonical(value, ascii=ascii)).hexdigest()


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def hashed(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def _object(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def _finite(text):
    value = float(text)
    check(math.isfinite(value), "nonfinite JSON number")
    return value


def parse(line):
    value = json.loads(
        line.decode("utf-8"),
        object_pairs_hook=_object,
        parse_constant=_finite,
        parse_float=_finite,
    )
    check(isinstance(value, dict), "expected JSON object")
    return value


def read(path):
    return parse(path.read_bytes())


def lines(path):
    with path.open("rb") as stream:
        for line in stream:
            yield parse(line)


def match(item, expected, *, optional=False):
    """Even when a field is optional, a conflicting value is never acceptable."""
    check(isinstance(item, dict), "expected record")
    for key, value in expected.items():
        if optional and key not in item:
            continue
        check(
            key in item and type(item[key]) is type(value) and item[key] == value,
            f"missing or inconsistent {key}",
        )


def clean(item):
    for field in ("diagnostic_only", "diagnostic", "timing_only", "smoke"):
        check(item.get(field, False) is False, "diagnostic or smoke record")


def device(receipt):
    """Only name, memory bytes and the CUDA version survive export."""
    match(receipt, dict(cuda="12.4"))
    name, size = receipt.get("name"), receipt.get("bytes")
    check(isinstance(name, str) and name in DEVICE_GIB, "unexpected pilot GPU")
    low, high = DEVICE_GIB[name]
    check(type(size) is int and low * 2**30 <= size <= high * 2**30, "wrong GPU memory")


def protocol(root, synthetic):
    raw = (root / "protocol.json").read_bytes()
    data = parse(raw)
    # The freeze records smoke receipt hashes. Never consume their timing panels.
    clean({k: v for k, v in data.items() if k != "smoke"})
    match(
        data,
        dict(
            pilot=PILOT,
            synthetic=synthetic,
            kind="SYNTHETIC" if synthetic else "EXPERIMENT",
            steps=144,
            s1_steps=96,
            batch=8,
            save_steps=8,
            learning_rate=1e-5,
            s1_seed=100,
            generations=8,
            required_gain=28,
            matched=False,
        ),
    )
    check(
        type(data.get("pairs")) is int and data["pairs"] in (2, 3),
        "invalid seed budget",
    )
    # Full freezes predate e513. A short observed trajectory never selects sparse.
    steps = STEPS
    if "schedule" in data:
        match(data, dict(schedule="sparse", pairs=2))
        steps = SPARSE_STEPS
    for field, expected in (
        ("ks", [1, 4]),
        ("seeds", list(range(1, data["pairs"] + 1))),
        ("eval_steps", list(steps)),
    ):
        check(canonical(data.get(field)) == canonical(expected), f"invalid {field}")
    match(
        data,
        dict(
            order_seed=20261213,
            execution_order=[f"I1-k{k}-s{s}" for s in data["seeds"] for k in (4, 1)],
        ),
    )
    check(
        all(hashed(data.get(f)) for f in ("base_model_id", "ifeval_protocol_id"))
        and data.get("math_pool"),
        "missing base, scoring or pool identity",
    )
    key = digest({k: v for k, v in data.items() if k != "protocol_id"})
    check(data.get("protocol_id") == key, "protocol digest mismatch")
    check(
        read(root / "evidence/freeze.json") == {"protocol_id": key},
        "wrong freeze receipt",
    )
    if not synthetic:
        fields = set(
            "pilot kind synthetic environment inputs_id base_model_id ifeval_protocol_id "
            "frozen_at_ns pairs seeds execution_order order_seed ks math_pool steps "
            "s1_steps batch learning_rate eval_steps save_steps smoke s1_seed "
            "generations recipe required_gain matched protocol_id".split()
        )
        if "schedule" in data:
            fields.add("schedule")
        check(
            data.keys() == fields and raw == canonical(data) + b"\n",
            "unexpected protocol fields or serialization",
        )
        match(data, dict(base_model_id=BASE, ifeval_protocol_id=E456))
        match(data["environment"], dict(python="3.11.18"))
        check(canonical(data["recipe"]) == canonical(RECIPE), "wrong training recipe")
        labels = {"S1", "I1-k1-s1", "I1-k4-s1", "eval"}
        check(
            isinstance(data.get("smoke"), dict) and data["smoke"].keys() == labels,
            "wrong timing receipt inventory",
        )
        for label in sorted(labels):
            receipt = root / "smoke" / label / "terminal.json"
            check(
                file_hash(receipt) == data["smoke"][label],
                "timing receipt digest mismatch",
            )
            match(read(receipt), dict(kind="TIMING", status="complete", returncode=0))
        check(
            type(data.get("frozen_at_ns")) is int
            and 0 < data["frozen_at_ns"] <= time_ns(),
            "missing or future protocol freeze",
        )
        info = read(root / "inputs.json")
        match(
            info,
            dict(
                pilot=PILOT,
                repo="Qwen/Qwen3-0.6B",
                base_model_id=BASE,
                revision="c1899de289a04d12100db370d81485cdf75e47ca",
                ifeval_protocol_id=E456,
                panel_id=PANEL,
                math_pool=POOL,
            ),
        )
        check(
            data["inputs_id"] == digest(info)
            and digest(info["base"]) == BASE
            and digest(info["ifeval_protocol"], ascii=False) == E456,
            "changed frozen inputs",
        )
        check(
            canonical(data["math_pool"]) == canonical(POOL),
            "unexpected pilot math pool",
        )
    return data


def identity(plan, stage, k, seed, model, source, attempt):
    check(isinstance(attempt, str) and attempt.strip(), "missing attempt identity")
    if not plan["synthetic"]:
        check(hashed(attempt), "invalid pilot attempt identity")
    return dict(
        pilot=PILOT,
        synthetic=plan["synthetic"],
        kind=plan["kind"],
        protocol_id=plan["protocol_id"],
        ifeval_protocol_id=plan["ifeval_protocol_id"],
        stage=stage,
        k=k,
        seed=seed,
        model_id=model,
        s1_source_id=source,
        attempt_id=attempt,
    )
