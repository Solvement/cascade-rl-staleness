"""Shared local JSON readers. Reject ambiguous keys before any joins."""

import json
import math
import re


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def finite_or_text(token):
    # Keep the failed observation printable in strict JSON and invalid as a number.
    value = float(token)
    return value if math.isfinite(value) else token


def require(test, message):
    if not test:
        raise ValueError(message)


def string(value):
    return isinstance(value, str) and bool(value.strip())


def sha(value):
    return string(value) and re.fullmatch("[0-9a-f]{64}", value) is not None


def read_object(text, source, *, keep_nonfinite=False):
    def reject(token):
        raise ValueError(f"nonfinite number {token}")

    def strict_float(token):
        return float(token) if math.isfinite(float(token)) else reject(token)

    try:
        obj = json.loads(
            text,
            object_pairs_hook=unique_object,
            parse_constant=str if keep_nonfinite else reject,
            parse_float=finite_or_text if keep_nonfinite else strict_float,
        )
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc
    require(isinstance(obj, dict), f"{source}: expected an object")
    return obj


def document(path, *, keep_nonfinite=False):
    return read_object(
        path.read_text(encoding="utf-8-sig"), path, keep_nonfinite=keep_nonfinite
    )


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            yield read_object(line, f"{path}:{i}")


def manifest(path, schema):
    doc = document(path)
    require(
        doc.get("schema") == schema and doc.get("kind") in ("SYNTHETIC", "EXPERIMENT"),
        f"expected {schema} with explicit kind",
    )
    return doc


def strict_bit(row, *, checks_required):
    bit = row.get("correct")
    require(type(bit) is bool, "expected boolean strict prompt correct")
    if checks_required or "instruction_correct" in row:
        checks = row.get("instruction_correct")
        require(
            isinstance(checks, list)
            and checks
            and all(type(c) is bool for c in checks)
            and all(checks) == bit,
            "inconsistent strict instruction decisions",
        )
    return int(bit)
