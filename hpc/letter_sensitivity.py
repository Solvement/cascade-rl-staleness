"""Post hoc shared-letter grids from sealed e440 answers. No resampling."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from string import ascii_lowercase

from cascade.ifeval_protocol import TARGETS, check, digest
from cascade.ifeval_rescore import verify_evidence, write_once
from cascade.provenance import file_sha256

E456 = "b26d74877a48553f7c7d5f1e91a23e14cfac3d633f1e38218e4f29720375f497"


def variants(item):
    key = item["key"]
    _, index, mark, minimum, draw = TARGETS[key]
    raw = item.get("raw_response", item["response"])
    check(item["raw_response_sha256"] == digest(raw.encode()), "Different raw response")
    answer = item["response"] if "raw_response" in item else item["answer"]
    bits = item["instruction_correct"].copy()
    counts = Counter(answer.lower())
    letters = {s: counts[s] >= minimum for s in ascii_lowercase+mark}
    check(bits.pop(index-1) is letters[draw.lower()], "Fixed draw mismatch")
    return {s: int(bit and all(bits)) for s, bit in letters.items()}


def grid(items):
    check(len(items) == 541 and len({x["key"] for x in items}) == 541, "Incomplete prompt set")
    changes = {x["key"]: variants(x) for x in items if x["key"] in TARGETS}
    check(changes.keys() == TARGETS.keys(), "Missing keys")
    fixed = sum(x["correct"] for x in items if x["key"] not in TARGETS)
    values = {x+y: fixed+changes[1122][x]+changes[1129][y]
              for x, y in product(ascii_lowercase, repeat=2)}
    check(values["tv"] == sum(x["correct"] for x in items), "Inconsistent anchored count")
    return dict(unaffected=fixed, tv=values["tv"], literal=fixed+changes[1122]["#"]+changes[1129]["!"],
                distribution=dict(Counter(values.values())), by_pair=values)


def collect(directory):
    summary = json.loads((directory/"summary.json").read_bytes())
    path = directory/"traces.jsonl"
    check(file_sha256(path) == summary["traces_sha256"]
          and file_sha256(directory/"ifeval_protocol.json") == E456, "Changed archive")
    cells = defaultdict(list)
    with path.open("rb") as f:
        for line in f:
            item = json.loads(line)
            if item.get("benchmark", "ifeval") == "ifeval":
                check(item["ifeval_protocol_id"] == E456, "Different protocol")
                key = item["stage"]+":"+str(item["seed"] or "greedy") if "raw_response" in item else "qwen"
                cells[key].append(item)
    check(cells, "Empty traces")
    verify_evidence(summary, E456, len(cells))
    return dict(diagnostic_only=True, traces_sha256=summary["traces_sha256"],
                counts={name: grid(rows) for name, rows in cells.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_once(args.output, collect(args.directory))
