"""Reject incomplete or mismatched training data before allocating a GPU."""
import hashlib
import json
import sys
from pathlib import Path


def verify_filter(root):
    report = json.loads((root / "math_filtered.summary.json").read_text())
    if not report["full_input_processed"] or report["kept_rows"] < 3000:
        raise ValueError("The four-pass MATH filter did not meet G0")
    if report["settings"]["samples"] != 4:
        raise ValueError("Expected exactly four draws per prompt")
    for name, key in (("math_train", "input"), ("math_filtered", "output")):
        payload = (root / (name + ".jsonl")).read_bytes()
        if hashlib.sha256(payload).hexdigest() != report[key + "_sha256"]:
            raise ValueError(f"MATH {key} hash mismatch")
    if len(payload.splitlines()) != report["kept_rows"]:
        raise ValueError("Wrong filtered row count")


if __name__ == "__main__":
    verify_filter(Path(sys.argv[1]))
