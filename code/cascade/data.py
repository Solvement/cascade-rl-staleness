"""Prepare decontaminated E0 train, validation, and KL-holdout files."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from .eval_assets import DEFAULT_ASSETS, read_jsonl
from .if_adapter import normalize_label
from .rewards import last_boxed, supports_math_target

IF_REPO = "allenai/RLVR-IFeval"
IF_REVISION = "47c03c73621c4aab2b824b7818681117d662770e"
MATH_REPO = "EleutherAI/hendrycks_math"
MATH_REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
BENCHMARK_SIZES = {"ifeval": 541, "ifbench": 300, "math500": 500}
MATH_CONFIGS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
MATH_SUFFIX = "\n\nShow your work and put your final answer in \\boxed{...}."
HOLDOUT_SIZE = 256
VALIDATION_SIZE = 200
NEAR_MIN_LENGTH = 32
CONTAINMENT_MIN_LENGTH = 100
SHINGLE_SIZE = 5
SHINGLE_OVERLAP = 0.65
NEAR_RATIO = 0.90


def _download(repo, revision, file):
    return hf_hub_download(repo, file, repo_type="dataset", revision=revision)


def _prompt_key(prompt):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", prompt.removesuffix(MATH_SUFFIX))).casefold()


def prompt_id(prompt):
    return hashlib.sha256(_prompt_key(prompt).encode()).hexdigest()


def _shingles(text):
    return {text[i:i + SHINGLE_SIZE] for i in range(len(text) - SHINGLE_SIZE + 1)}


class BenchmarkIndex:
    """Find normalized copies and high-similarity pairs with a shingle index."""

    def __init__(self, rows):
        self.rows = [(benchmark, row_id, _prompt_key(prompt)) for benchmark, row_id, prompt in rows]
        self.exact = defaultdict(list)
        self.postings = defaultdict(list)
        self.shingle_counts = []
        for index, (_, _, key) in enumerate(self.rows):
            self.exact[key].append(index)
            shingles = _shingles(key)
            self.shingle_counts.append(len(shingles))
            for shingle in shingles:
                self.postings[shingle].append(index)

    def matches(self, key):
        exact = self.exact.get(key, ())
        matches = [(index, "exact", 1.0) for index in exact]
        if len(key) >= NEAR_MIN_LENGTH:
            shingles = _shingles(key)
            candidates = Counter(index for token in shingles for index in self.postings.get(token, ()))
            for index, common in sorted(candidates.items()):
                if index in exact:
                    continue
                other = self.rows[index][2]
                if len(other) < NEAR_MIN_LENGTH:
                    continue
                if common < SHINGLE_OVERLAP * min(len(shingles), self.shingle_counts[index]):
                    continue
                short, long = sorted((key, other), key=len)
                if len(short) >= CONTAINMENT_MIN_LENGTH and short in long:
                    matches.append((index, "contained", 1.0))
                elif 2 * len(short) >= NEAR_RATIO * (len(short) + len(long)):
                    matcher = SequenceMatcher(None, key, other, autojunk=False)
                    if matcher.quick_ratio() < NEAR_RATIO:
                        continue
                    similarity = matcher.ratio()
                    if similarity >= NEAR_RATIO:
                        matches.append((index, "near", round(similarity, 6)))
        return [
            {"benchmark": self.rows[index][0], "id": self.rows[index][1], "match": kind, "similarity": score}
            for index, kind, score in matches
        ]


def _benchmark_index(assets_dir):
    manifest = json.loads((assets_dir / "manifest.json").read_text(encoding="utf-8"))
    records = []
    sources = {}
    for name, count in BENCHMARK_SIZES.items():
        path = assets_dir / f"{name}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest["benchmarks"][name]:
            raise ValueError(f"{path} differs from the prepared asset manifest")
        rows = read_jsonl(path)
        if len(rows) != count or len({row["id"] for row in rows}) != count:
            raise ValueError(f"Expected {count} distinct benchmark IDs in {path}")
        if any(not _prompt_key(row["prompt"]) for row in rows):
            raise ValueError(f"Empty benchmark prompt in {path}")
        sources[name] = {"rows": count, "sha256": digest, "source": manifest["source_revisions"][name]}
        records.extend((name, row["id"], row["prompt"]) for row in rows)
    return BenchmarkIndex(records), sources


def _split(rows, domain, benchmark):
    unique = {}
    conflicts = set()
    source_count = 0
    for prompt, target in rows:
        source_count += 1
        key = _prompt_key(prompt)
        previous = unique.setdefault(key, (prompt, target))
        if previous[1] != target:
            conflicts.add(key)
    removed = []
    keys = sorted(
        unique.keys() - conflicts,
        key=lambda key: hashlib.sha256(f"e0-v1/{domain}/{key}".encode()).digest(),
    )
    clean = []
    for key in keys:
        prompt, target = unique[key]
        matches = benchmark.matches(key)
        if matches:
            removed.append({"prompt_id": prompt_id(prompt), "matches": matches})
        else:
            clean.append({"prompt": prompt, "target": target})
    if len(clean) <= HOLDOUT_SIZE + VALIDATION_SIZE:
        raise ValueError(f"Only {len(clean)} usable {domain} prompts")
    cutoff = HOLDOUT_SIZE + VALIDATION_SIZE
    splits = {"train": clean[cutoff:], "holdout": clean[:HOLDOUT_SIZE], "validation": clean[HOLDOUT_SIZE:cutoff]}
    report = {
        "candidate_rows": source_count,
        "repeated_rows": source_count - len(unique),
        "conflicting_prompts": len(conflicts),
        "benchmark_exclusions": removed,
        "outputs": {split: len(items) for split, items in splits.items()},
    }
    return splits, report


def _if_rows():
    path = _download(IF_REPO, IF_REVISION, "data/train-00000-of-00001.parquet")
    for row in pq.read_table(path).to_pylist():
        message, = row["messages"]
        if message["role"] != "user" or not message["content"].strip():
            raise ValueError("Expected a nonempty single-user source prompt")
        label = normalize_label(json.loads(row["ground_truth"]), row["constraint"])
        yield message["content"], json.dumps(label, ensure_ascii=False, sort_keys=True)


def _math_rows():
    for config in MATH_CONFIGS:
        path = _download(MATH_REPO, MATH_REVISION, f"{config}/train-00000-of-00001.parquet")
        for row in pq.read_table(path, columns=["problem", "solution"]).to_pylist():
            prompt = row["problem"]
            gold = last_boxed(row["solution"])
            if gold and supports_math_target(gold):
                yield prompt + MATH_SUFFIX, gold


def _write_text(path, chunks):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as file:
            temporary_path = Path(file.name)
            file.writelines(chunks)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _write_rows(path, rows):
    _write_text(path, (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def _split_ids(datasets):
    split_ids = {
        f"{domain}_{split}.jsonl": [prompt_id(row["prompt"]) for row in rows]
        for domain, (splits, _) in datasets.items()
        for split, rows in splits.items()
    }
    id_sets = {name: set(ids) for name, ids in split_ids.items()}
    if any(len(ids) != len(id_sets[name]) for name, ids in split_ids.items()):
        raise ValueError("A split has duplicate normalized prompt IDs")
    overlaps = {
        f"{left} / {right}": len(id_sets[left] & id_sets[right])
        for left, right in combinations(id_sets, 2)
    }
    if any(overlaps.values()):
        raise ValueError(f"Normalized prompt IDs overlap across splits: {overlaps}")
    return split_ids, overlaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"), help="Output directory")
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS, help="Prepared benchmark assets")
    args = parser.parse_args()
    index, benchmark_sources = _benchmark_index(args.assets_dir)
    datasets = {name: _split(rows, name, index) for name, rows in (("if", _if_rows()), ("math", _math_rows()))}
    split_ids, overlaps = _split_ids(datasets)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"benchmarks": benchmark_sources, "split_id_intersections": overlaps, "domains": {}}
    for domain, (splits, exclusions) in datasets.items():
        report["domains"][domain] = exclusions
        for split, rows in splits.items():
            path = args.out / f"{domain}_{split}.jsonl"
            _write_rows(path, rows)
            print(f"{path} ({len(rows):,} rows)")
        print(f"{domain}: removed {len(exclusions['benchmark_exclusions'])} benchmark matches")
    _write_text(args.out / "split_ids.json", (json.dumps(split_ids, indent=2) + "\n",))
    _write_text(args.out / "dedup_report.json", (json.dumps(report, indent=2) + "\n",))


if __name__ == "__main__":
    main()
