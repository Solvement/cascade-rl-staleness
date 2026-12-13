"""Reconcile committed MATH filter files without sampling or changing the training pool."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from cascade.data import prompt_id
from cascade.provenance import QWEN, content_id, file_sha256


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def verify(root):
    report = json.loads((root / "math_filtered.summary.json").read_bytes())
    settings = report["settings"]
    snapshot = settings["model_files_sha256"]
    required = dict(seed=42, samples=4, temperature=1., top_p=1., top_k=-1, repetition_penalty=1.,
                    max_new_tokens=2048, enable_thinking=False, model_revision=QWEN["revision"])
    if (snapshot != QWEN["sha256"] or not all(settings[k] == v for k, v in required.items())
            or not report["full_input_processed"]):
        raise ValueError("Incomplete or unexpected filter protocol")
    paths = {k: root / f"math_{k}.jsonl" for k in ("train", "validation", "holdout", "filtered",
                                                     "filtered.decisions", "filtered.responses")}
    hashes = {k: file_sha256(path) for k, path in paths.items()}
    for key, field in (("train", "input"), ("filtered", "output"), ("filtered.responses", "responses")):
        if hashes[key] != report[field + "_sha256"]:
            raise ValueError(f"Changed {key}")
    val, kl = [{prompt_id(r["prompt"]) for r in rows(paths[k])} for k in ("validation", "holdout")]
    seen = set()
    counts = Counter()
    evidence = rows(paths["filtered.responses"])
    kept = rows(paths["filtered"])
    tokens = 0
    for i, (r, d) in enumerate(zip(rows(paths["train"]), rows(paths["filtered.decisions"]), strict=True)):
        pid = prompt_id(r["prompt"])
        if pid in seen or pid != d["id"] or d["input_line"] != i + 1:
            raise ValueError("Unmatched filter decision")
        seen.add(pid)
        seed = int(hashlib.sha256(f'42:{pid}'.encode()).hexdigest()[:16], 16) % (2**63)
        rewards = []
        for sample in range(4):
            item = next(evidence, {})
            expected = dict(r, prompt_id=pid, group_id=i, sample=sample, seed=seed)
            if (not all(item.get(k) == v for k, v in expected.items())
                    or not isinstance(item.get("completion"), str)
                    or type(item.get("reward")) not in (int, float) or item["reward"] not in (0, 1)):
                raise ValueError("Inconsistent draw identity or reward")
            rewards.append(item["reward"])
        passes = int(sum(rewards))
        eligible = 1 <= passes <= 3
        if (d["passes"] != passes or d["rewards"] != rewards or d["keep"] is not eligible
                or (eligible and next(kept, None) != r)):
            raise ValueError("Eligibility mismatch")
        counts[passes] += 1
        tokens += d["completion_tokens"]
    total = len(seen)
    n = sum(counts[i] for i in (1, 2, 3))
    if (next(evidence, None) is not None or next(kept, None) is not None
            or report["pass_counts"] != {str(k): counts[k] for k in range(5)}
            or not total == report["input_rows"] == report["requested_rows"] == report["processed_rows"]
            or n != report["kept_rows"] or tokens != report["profile"]["completion_tokens"]):
        raise ValueError("Filter totals mismatch")
    if seen & (val | kl) or val & kl:
        raise ValueError("Overlapping splits")
    return dict(input_count=total, validation=len(val), holdout=len(kl), overlap=0, draws=4*total,
                kept=n, pass_counts=report["pass_counts"], seed=42, hashes=hashes, model_id=content_id(snapshot),
                profile=report["profile"], meets_count_gate=n >= 3000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = verify(args.root)
    print(json.dumps(result, sort_keys=True))
    if (result["input_count"], result["validation"], result["holdout"]) != (6947, 200, 256):
        raise SystemExit("Unexpected production split")
    if not result["meets_count_gate"]:
        raise SystemExit("Fewer than 3000 eligible prompts. Stop before downstream training.")
