"""e440. Keep the original Google source and isolate just its two letter draws."""
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import string
import sys
from threading import RLock

from cascade.eval_contract import FROZEN
from cascade.provenance import file_sha256

REV = "4f8b1d34ffe4f6440b4ed5a14af16b22699e8546"
RULE = "e4ca5ed25d2b69d2568be3a3746f48d328ceab14fd76da7a7a5131df583f8af8"
SEAL = "ee72239b9c2178ec7df32f87d6d1d5e1bf1100d3609addceb4d5842f1ec58686"
# prompt position and instruction position are one-based, as in e443.
TARGETS = {1122: (20, 2, "#", 4, "t"), 1129: (23, 1, "!", 6, "V")}
LOCK = RLock()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(data):
    return sha256(data).hexdigest()


def identity(value):
    return digest(canonical(value))


def seed_hex(key):
    return digest(f"{REV}|{key}".encode("ascii"))


class _Choice:
    """A one-draw facade. No mutation or reseeding of process-wide random state."""
    def __init__(self, key):
        self.key = key
        self.calls = []

    def choice(self, letters):
        check(not self.calls and letters == list(string.ascii_letters), "Unexpected IFEval RNG call")
        rng = random.Random(int.from_bytes(bytes.fromhex(seed_hex(self.key)), "big", signed=False))
        value = rng.choice(letters)
        check(value == TARGETS[self.key][-1], "e443 character mismatch")
        self.calls.append(value)
        return value


@contextmanager
def letter_state(row):
    key = row["key"]
    # The frozen checker imports random into instructions.py. Redirect just that
    # module reference while the original constructor is executing. No global
    # getstate/setstate pair can accidentally roll back a concurrent generator.
    with LOCK:
        if key not in TARGETS:
            yield None
            return
        from instruction_following_eval import instructions

        _, index, mark, minimum, expected = TARGETS[key]
        check(type(key) is int and row["instruction_ids"][index-1] == "keywords:letter_frequency"
              and row["kwargs"][index-1] == dict(letter=mark, let_relation="at least", let_frequency=minimum),
              "Unexpected punctuation instruction")
        proxy = _Choice(key)
        original = instructions.random
        check(original is random, "Unexpected checker RNG binding")
        instructions.random = proxy
        try:
            yield proxy
            check(proxy.calls == [expected], "Expected exactly one official letter draw")
        finally:
            instructions.random = original


def strict(scorer, row, answer):
    example = scorer.InputExample(row["key"], row["instruction_ids"], row["prompt"],
                                  [dict(kwargs) for kwargs in row["kwargs"]])
    with letter_state(row):
        result = scorer.test_instruction_following_strict(example, {row["prompt"]: answer})
    bits = result.follow_instruction_list
    check(type(bits) is list and len(bits) == len(row["instruction_ids"]) > 0
          and all(type(bit) is bool for bit in bits) and result.follow_all_instructions is all(bits),
          "Invalid strict IFEval decision")
    return dict(correct=result.follow_all_instructions, instruction_correct=bits)


def protocol(assets):
    from cascade.evaluate import strict_scorer

    assets = Path(assets).resolve()
    pins = {k: v for k, v in FROZEN["scorers"].items() if "instruction_following_eval/" in k}
    raw = (assets/"ifeval.jsonl").read_bytes()
    check(len(pins) == 4 and FROZEN["source_revisions"]["ifeval"][1] == REV
          and digest(raw) == FROZEN["benchmarks"]["ifeval"]["sha256"]
          and all(file_sha256(assets/k) == v for k, v in pins.items()), "Unverified IFEval files")
    rows = list(map(json.loads, raw.splitlines()))
    check(len(rows) == len({x["key"] for x in rows}) == 541, "Wrong IFEval roster")
    strict_scorer(assets, "ifeval")
    for file in pins:
        module = file.removeprefix("scorers/").removesuffix(".py").replace("/", ".")
        check(Path(sys.modules[module].__file__).resolve() == (assets/file).resolve(),
              "Imported a different official checker")
    from instruction_following_eval import instructions_registry
    from langdetect import DetectorFactory

    check(DetectorFactory.seed == 0, "Language detector drift")
    draws = []
    for key, (position, index, _, _, expected) in TARGETS.items():
        row = rows[position-1]
        check(row["key"] == key, "Wrong IFEval order")
        tag = row["instruction_ids"][index-1]
        with letter_state(row) as rng:
            item = instructions_registry.INSTRUCTION_DICT[tag](tag)
            item.build_description(**row["kwargs"][index-1])
            letter = item.get_instruction_args()["letter"]
            check(letter == expected.lower(), "Wrong lowercase character")
            draws.append(dict(key=key, prompt_position_one_based=position,
                              instruction_position_one_based=index, sha256=seed_hex(key),
                              raw_choice=rng.calls[0], letter=letter))
    return dict(schema="cascade-ifeval-e440-v1", google_revision=REV, rule_sha256=RULE,
                draws_sha256=SEAL, draws=draws, roster_sha256=digest(raw), checker_sha256=pins,
                python=platform.python_version(), implementation=platform.python_implementation(),
                system=platform.system(), machine=platform.machine(), langdetect_seed=0,
                dependencies={p: version(p) for p in ("nltk", "langdetect", "absl-py", "immutabledict")},
                wrapper_sha256=file_sha256(Path(__file__)))


def require_protocol(assets):
    """Only an independently recorded scoring environment can produce formal rows."""
    value = protocol(assets)
    key = identity(value)
    path = os.environ.get("CASCADE_IFEVAL_PROTOCOL_FILE")
    check(value["system"] == "Linux" and value["implementation"] == "CPython"
          and path and os.environ.get("CASCADE_IFEVAL_PROTOCOL_ID") == key
          and Path(path).read_bytes() == canonical(value), "Missing or different frozen e440 scoring environment")
    return key


def binding(key, response):
    return dict(ifeval_protocol_id=key, raw_response_sha256=digest(response.encode("utf-8")))
