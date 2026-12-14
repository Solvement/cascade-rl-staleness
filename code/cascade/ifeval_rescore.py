"""Separate e440 scoring and clean-process replay. No model loading or generation."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from cascade.ifeval_protocol import (
    TARGETS, binding, canonical, check, digest, identity, protocol, require_protocol, strict,
)
from cascade.provenance import file_sha256

BASE_TRACE = "a8185aac2c2e7616504d861f472a0e6e011e13724a14b9de6340e1d4331d8b81"
BASE_SUMMARY = "e507d738fc3c617cf952182586789f37c10ae6b841cce323f9cb7e4b65214575"
B0_PROTOCOL = "5fadb7ba4f19ed95f2e20cab6fc5c4673ad1caf1056d095d3a691bb893ae2d92"
B0_RUNTIME = "b8822109213b9319c1a2ea9e88fea63d06316b34c8a6b060f7d52def48f79571"
DECISIONS = ("correct", "instruction_correct")


def write_once(path, record):
    with path.open("xb") as f:
        f.write(canonical(record))
        f.flush()
        os.fsync(f.fileno())


def changed(row, first, new):
    for verdict in (first, new):
        bits = verdict["instruction_correct"]
        check(type(bits) is list and len(bits) == len(row["instruction_ids"]) > 0
              and all(type(x) is bool for x in bits) and verdict["correct"] is all(bits),
              "Malformed first or replayed verdict")
    diff = [i for i, (a, b) in enumerate(zip(first["instruction_correct"], new["instruction_correct"],
                                            strict=True), 1) if a != b]
    check(not diff or (row["key"] in TARGETS and diff == [TARGETS[row["key"]][1]]),
          f"Unexpected instruction difference for key {row['key']} at {diff}")
    return diff


def converted(original, row, scorer, key, batch_hash=None):
    b0 = batch_hash is not None
    raw = original["raw_response" if b0 else "response"]
    values = strict(scorer, row, original["response" if b0 else "answer"])
    first = {k: original[k] for k in DECISIONS}
    extra = dict(first_verdict=first, original_row_sha256=identity(original),
                 changed_instructions=changed(row, first, values), **binding(key, raw))
    if b0:
        extra["original_batch_sha256"] = batch_hash
    check(not original.keys() & extra.keys(), "Refusing already rescored rows")
    return {**original, **values, **extra}


def base_rows(source, roster, scorer, key, manifest):
    from cascade.evaluate import final_answer

    traces = (source/"traces.jsonl").read_bytes()
    summary = (source/"summary.json").read_bytes()
    check(digest(traces) == BASE_TRACE and digest(summary) == BASE_SUMMARY, "Wrong archived Qwen base")
    manifest.update(original_traces_sha256=BASE_TRACE, original_summary_sha256=BASE_SUMMARY,
                    model_id=json.loads(summary)["model_id"], source_label="qwen-1.7b-base")
    for original, row in zip(map(json.loads, traces.splitlines()), roster, strict=True):
        check(all(original[k] == v for k, v in row.items()) and original["benchmark"] == "ifeval"
              and original["answer"] == final_answer(original["response"]), "Wrong Qwen input or answer")
        yield converted(original, row, scorer, key)


def b0_rows(source, bundle, key, manifest, mode):
    from cascade import b0_production as prod

    current, requests, scorer = bundle
    # This one pre-e440 producer is identified by its complete sealed protocol,
    # including all six original source hashes. Never relabel the generator.
    path = source/"protocol.json"
    check(file_sha256(path) == B0_PROTOCOL and file_sha256(source/"runtime.json") == B0_RUNTIME,
          "Wrong archived B0 generation protocol")
    legacy = prod.read_file(path)
    expected = dict(current, source_sha256=legacy["source_sha256"])
    runtime = prod.open_campaign(source, expected, requests, "EXPERIMENT", create=False)
    campaign = identity([legacy, runtime])
    check(runtime["generation_config_fields"] == {"eos_token_id": 151645}, "Wrong B0 EOS")
    manifest.update(original_protocol_sha256=B0_PROTOCOL, campaign_id=campaign,
                    original_runtime_sha256=file_sha256(source/"runtime.json"), batches={})
    for name, stage, seed, rows in prod.batches(requests, mode=mode):
        path = source/name
        sha = file_sha256(path)
        cells = prod.load_batch(path, stage, rows, seed, "EXPERIMENT", campaign)
        check(file_sha256(path) == sha, "Changed B0 batch during read")
        manifest["batches"][name] = sha
        for original, row in zip(cells, rows, strict=True):
            check(original["kv_cache_token_capacity"] >= 32768, "Missing B0 KV evidence")
            yield converted(original, row, scorer, key, sha)


def replay(path, assets, key, family):
    from cascade.evaluate import strict_scorer, final_answer
    from cascade.b0 import response_for_checker
    from cascade.b0_assets import STAGES, SEEDS

    check(identity(protocol(assets)) == key, "Independent scoring environment differs")
    scorer = strict_scorer(assets.resolve(), "ifeval")
    roster = {r["key"]: r for r in map(json.loads, (assets/"ifeval.jsonl").read_bytes().splitlines())}
    seen = set()
    count = total = 0
    with path.open("rb") as f:
        for line in f:
            item = json.loads(line)
            b0 = family == "b0"
            if not b0 and item["benchmark"] != "ifeval":
                continue
            row = roster[item["key"]]
            address = (item.get("stage"), item.get("seed"), item["key"]) if b0 else item["key"]
            check(address not in seen, "Duplicate IFEval cell")
            seen.add(address)
            raw = item["raw_response" if b0 else "response"]
            if b0:
                seed = item["seed"]
                check(item["stage"] in STAGES and item["kind"] == "EXPERIMENT"
                      and item["timing_only"] is False and "first_verdict" in item
                      and (seed is None or type(seed) is int and seed in SEEDS)
                      and item["mode"] == ("greedy" if seed is None else "sample"),
                      "Wrong B0 address or provenance")
                parsed = response_for_checker(raw)
                check(all(item[k] == v for k, v in parsed.items()), "B0 parser mismatch")
                answer = parsed["response"]
            else:
                answer = final_answer(raw)
                check(item["answer"] == answer and all(item[k] == v for k, v in row.items()),
                      "Qwen roster or parser mismatch")
            decision = strict(scorer, row, answer)
            expected = {**decision, **binding(key, raw)}
            check(identity({k: item[k] for k in expected}) == identity(expected), "Strict e440 replay failed")
            if "first_verdict" in item:
                stripped = dict(item)
                first = stripped.pop("first_verdict")
                old = stripped.pop("original_row_sha256")
                check(changed(row, first, decision) == stripped.pop("changed_instructions"), "Changed delta")
                if b0:
                    stripped.pop("original_batch_sha256")
                for field in binding(key, raw):
                    stripped.pop(field)
                check(identity({**stripped, **first}) == old, "Original verdict or row changed")
            count += 1
            total += len(decision["instruction_correct"])
    if family == "b0":
        passes = (None, *SEEDS) if any(seed is not None for _, seed, _ in seen) else (None,)
        check(seen == {(s, seed, k) for s in STAGES for seed in passes for k in roster},
              "Incomplete B0 replay")
    else:
        check(seen == roster.keys(), "Incomplete Qwen replay")
    return dict(schema="ifeval-replay-e440-v1", ifeval_protocol_id=key, traces_sha256=file_sha256(path),
                prompts=count, instructions=total)


def verify_evidence(summary, key, passes=1):
    expected = dict(schema="ifeval-replay-e440-v1", ifeval_protocol_id=key,
                    traces_sha256=summary["traces_sha256"], prompts=541*passes, instructions=834*passes)
    check(summary.get("ifeval_protocol_id") == key and summary.get("ifeval_replay") == expected,
          "Missing, mixed or incomplete IFEval replay")


def certify(path, assets, key, family, passes=1):
    sha = file_sha256(path)
    with TemporaryDirectory() as d:
        report = Path(d)/"replay.json"
        subprocess.run([sys.executable, "-B", "-m", "cascade.ifeval_rescore", "replay",
                        "--source", str(path), "--assets-dir", str(assets), "--output", str(report),
                        "--key", key, "--family", family], check=True, timeout=7200)
        evidence = dict(ifeval_protocol_id=key, ifeval_replay=json.loads(report.read_bytes()))
    check(file_sha256(path) == sha, "Traces changed during replay")
    verify_evidence(dict(traces_sha256=sha, **evidence), key, passes)
    return evidence


def publish(source, dest, assets, bundle_root, mode, diagnostic):
    from cascade.evaluate import strict_scorer
    from cascade.b0_assets import load_assets

    check(not dest.exists() and not dest.resolve().is_relative_to(source.resolve()), "Require a new destination")
    value = protocol(assets)
    key = identity(value) if diagnostic else require_protocol(assets)
    check(identity(value) == key, "Changing scoring environment")
    family = "qwen" if mode == "base" else "b0"
    manifest = dict(schema="ifeval-e440-archive-v1", mode=mode, diagnostic_only=diagnostic,
                    kind="DIAGNOSTIC" if diagnostic else "EXPERIMENT")
    if family == "qwen":
        roster = list(map(json.loads, (assets/"ifeval.jsonl").read_bytes().splitlines()))
        rows = base_rows(source, roster, strict_scorer(assets.resolve(), "ifeval"), key, manifest)
    else:
        rows = b0_rows(source, load_assets(bundle_root, assets), key, manifest, mode)
    passes = {"base": 1, "greedy": 4, "both": 36}[mode]
    counts = Counter()
    tmp = dest.with_name(dest.name+".pending")
    tmp.mkdir()
    totals = {}
    try:
        write_once(tmp/"ifeval_protocol.json", value)
        path = tmp/"traces.jsonl"
        with path.open("xb") as f:
            for item in rows:
                split = item.get("mode", "greedy")
                counts[split] += 1
                record = totals.setdefault(item.get("stage", "qwen-1.7b-base"), {}).setdefault(split, Counter())
                record.update(n=1, correct=int(item["correct"]),
                              original_correct=int(item["first_verdict"]["correct"]),
                              changed_bits=len(item["changed_instructions"]),
                              changed_prompts=int(item["first_verdict"]["correct"] != item["correct"]),
                              instructions=len(item["instruction_correct"]),
                              instructions_passed=sum(item["instruction_correct"]))
                f.write(canonical(item)+b"\n")
        check(counts["greedy"] == 541*(1 if family == "qwen" else 4)
              and counts["sample"] == (17312 if mode == "both" else 0), "Wrong e440 coverage")
        manifest.update(counts=dict(counts), totals=totals, traces_sha256=file_sha256(path),
                        **certify(path, assets, key, family, passes))
        check(not dest.exists(), "Destination appeared during replay")
        write_once(tmp/"summary.json", manifest)
        tmp.rename(dest)
    except Exception as exc:
        # Keep the partial output and the failing step. Never publish it.
        write_once(tmp/"failed.json", {"error_type": type(exc).__name__, "counts": counts})
        raise
    return identity(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=Path("artifacts/raw/eval"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--bundle-root", type=Path, default=Path("artifacts/raw/b0-scored"))
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--key")
    parser.add_argument("--family", choices=("b0", "qwen"))
    parser.add_argument("command", choices=("seal", "replay", "base", "greedy", "both"))
    args = parser.parse_args()
    if args.command == "seal":
        value = protocol(args.assets_dir)
        write_once(args.output, value)
        print(identity(value))
    elif args.command == "replay":
        check(args.source and args.family and args.key, "Require independent replay inputs")
        write_once(args.output, replay(args.source, args.assets_dir, args.key, args.family))
    else:
        check(args.source, "Require original archived answers")
        print(publish(args.source, args.output, args.assets_dir, args.bundle_root, args.command, args.diagnostic))


if __name__ == "__main__":
    main()
