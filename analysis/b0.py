"""Independent B0 campaign summary. Timing outputs are never eligible."""

from collections import Counter
from itertools import combinations

from . import ifeval
from .inputs import document, manifest, records, require, sha, strict_bit, string
from .metrics import IF_N, transitions
from .s1 import file_hash

# References in tenths of a percentage point.
REFERENCES = {"SFT": 708, "RLHF": 501, "IFRL": 904, "MathRL": 921}
SAMPLES = tuple(range(1101, 1109))
# SHA-256 of the ordered key array in the frozen 541-row Google input.
ROSTER_ID = "608f0f28c87981be16c3808d5aaf2660b784aebe71e20d038f0a9f9576e3d16f"
# Canonical hash of sorted original row digests from the 68 saved greedy batches.
GREEDY_ORIGINALS = "0f95c628fd5e462565aff03ba7b0c4ca9c6ef44e7671ddb9820d050fe9bd85f9"
BASE_TRACE = "a8185aac2c2e7616504d861f472a0e6e011e13724a14b9de6340e1d4331d8b81"
BASE_SUMMARY = "e507d738fc3c617cf952182586789f37c10ae6b841cce323f9cb7e4b65214575"
GENERATION = "5fadb7ba4f19ed95f2e20cab6fc5c4673ad1caf1056d095d3a691bb893ae2d92"
RUNTIME = "b8822109213b9319c1a2ea9e88fea63d06316b34c8a6b060f7d52def48f79571"


def load_cells(rows, keys, *, expected=None, selected=None, campaign=None):
    cells = {"sample": {}, "greedy": {}}
    originals = []
    for i, entry in enumerate(rows, 1):
        row, original = entry if expected is not None else (entry, None)
        stage, key, mode = row.get("stage"), row.get("key"), row.get("mode")
        require(row.get("timing_only", False) is False, f"row {i}: timing data")
        require(
            string(stage) and stage in REFERENCES and type(key) is int and key in keys,
            f"row {i}: unknown stage or prompt key",
        )
        require("seed" in row, f"row {i}: missing seed")
        seed = row["seed"]
        require(
            (mode == "sample" and type(seed) is int and seed in SAMPLES)
            or (mode == "greedy" and seed is None),
            f"row {i}: invalid mode/seed",
        )
        address = (stage, key, seed)
        require(address not in cells[mode], f"duplicate {mode} cell {address}")
        if expected is not None:
            answer, bits = ifeval.check_row(row, expected, b0=True, original=original)
            require(
                row.get("kind") == "EXPERIMENT"
                and row.get("campaign_id") == campaign
                and sha(campaign),
                "wrong B0 campaign or synthetic cell",
            )
            if selected is not None and key in ifeval.KEYS:
                selected.setdefault((mode, stage), {})[key, seed] = (answer, bits)
            if mode == "greedy":
                require(sha(row.get("original_row_sha256")), "missing B0 first verdict")
                originals.append(row["original_row_sha256"])
        else:
            require(
                ifeval.ID not in row, "versioned IFEval cell in unversioned campaign"
            )
        require(type(row.get("truncated")) is bool, f"row {i}: missing truncation flag")
        cells[mode][address] = (
            strict_bit(row, checks_required=False),
            row["truncated"],
        )
    if originals:
        require(
            ifeval.digest(sorted(originals)) == GREEDY_ORIGINALS,
            "different B0 greedy originals or first verdicts",
        )
    return cells


def summarize(cells, keys, seeds):
    # The roster and the seed set come from the protocol, never observed coverage.
    n = len(seeds)
    size = n * IF_N
    totals, bits, stages = {}, {}, {}
    for stage, reference in REFERENCES.items():
        bits[stage] = {}
        totals[stage] = dict.fromkeys(keys, 0)
        truncated = 0
        for key in keys:
            for seed in seeds:
                address = stage, key, seed
                require(address in cells, f"missing cell {address}")
                bit, cut = cells[address]
                bits[stage][key, seed] = bit
                totals[stage][key] += bit
                truncated += cut
        count = sum(totals[stage].values())
        score = stages[stage] = {
            "accuracy_pct": 100 * count / size,
            "correct": count,
            "n": size,
            "truncated": truncated,
            "by_prompt_pct": {str(k): 100 * v / n for k, v in totals[stage].items()},
        }
        if seeds == SAMPLES:
            # Compare exact integers at the strict two-point cutoff.
            difference = 1000 * count - reference * size
            score.update(
                reference_pct=reference / 10,
                deviation_pp=difference / (10 * size),
                absolute_deviation_pp=abs(difference) / (10 * size),
                over_two_points=abs(difference) > 20 * size,
            )
    pairs = []
    for a, b in combinations(REFERENCES, 2):
        delta = {str(key): 100 * (totals[b][key] - totals[a][key]) / n for key in keys}
        pairs.append(
            {
                "from": a,
                "to": b,
                "by_prompt_change_pp": delta,
                "mean_change_pp": sum(delta.values()) / IF_N,
                "prompts_up": sum(x > 0 for x in delta.values()),
                "prompts_down": sum(x < 0 for x in delta.values()),
                "prompts_tied": sum(x == 0 for x in delta.values()),
                "paired_cell_transitions": transitions(bits[a], bits[b]),
            }
        )
    return {"stages": stages, "pairs": pairs, "cells": len(cells)}


def sensitivity(summary, selected, mode, seeds):
    """Sum all sample seeds before evaluating the shared character pairs."""
    counts = {}
    for stage, score in summary["stages"].items():
        values, literal = ifeval.alternatives(
            score["correct"], selected.get((mode, stage), {}), seeds
        )
        counts[stage] = values
        diagnostic = dict(
            min_correct=min(values), max_correct=max(values), literal_correct=literal
        )
        if mode == "sample":
            flags = [
                abs(1000 * x - REFERENCES[stage] * score["n"]) > 20 * score["n"]
                for x in values
            ]
            diagnostic["reference_flag_flips"] = sum(
                x != score["over_two_points"] for x in flags
            )
        score["letter_sensitivity"] = diagnostic

    def literal(stage):
        return summary["stages"][stage]["letter_sensitivity"]["literal_correct"]

    for pair in summary["pairs"]:
        changes = [
            b - a for a, b in zip(counts[pair["from"]], counts[pair["to"]], strict=True)
        ]
        pair["letter_sensitivity"] = dict(
            min_delta=min(changes),
            max_delta=max(changes),
            literal_delta=literal(pair["to"]) - literal(pair["from"]),
            n=IF_N * len(seeds),
        )


def b0(path, *, protocol=None, archive=False):
    doc = manifest(path, "cascade-b0-1")
    require(
        protocol is None
        and ifeval.ID not in doc
        and (archive or doc["kind"] == "SYNTHETIC"),
        "old B0 campaigns need --archive, use --ifeval-rescore for e440",
    )
    require(
        doc.get("timing_only") is False and doc.get("metric") == "ifeval_prompt_strict",
        "expected a scored strict campaign, timing data forbidden",
    )
    roster = doc.get("prompt_keys")
    require(
        isinstance(roster, list)
        and len(roster) == IF_N
        and all(type(k) is int for k in roster)
        and len(set(roster)) == IF_N,
        "expected 541 unique integer prompt keys",
    )
    provenance = doc.get("stages")
    require(
        isinstance(provenance, dict) and provenance.keys() == REFERENCES.keys(),
        "expected all four stage manifests",
    )
    for stage, info in provenance.items():
        hashes = info.get("tokenizer_sha256") if isinstance(info, dict) else None
        require(
            isinstance(info, dict)
            and string(info.get("revision"))
            and (
                sha(hashes)
                or (
                    isinstance(hashes, dict)
                    and hashes
                    and all(
                        string(name) and sha(value) for name, value in hashes.items()
                    )
                )
            ),
            f"{stage}: missing revision or tokenizer hash",
        )
    require(string(doc.get("traces")), "missing traces path")
    path_traces = path.parent / doc["traces"]
    cells = load_cells(records(path_traces), set(roster))
    if "counts" in doc:
        require(
            doc.get("counts") == {mode: len(rows) for mode, rows in cells.items()},
            "B0 declared coverage differs from traces",
        )
    greedy_only = doc.get("counts") == {"sample": 0, "greedy": len(REFERENCES) * IF_N}
    kind = "HISTORICAL" if doc["kind"] == "EXPERIMENT" else doc["kind"]
    return campaign_summary(kind, provenance, cells, sorted(roster), greedy_only)


def campaign_summary(kind, provenance, cells, keys, greedy_only):
    return {
        "kind": kind,
        "schema": "cascade-b0-report-1",
        "provenance": provenance,
        "sample_seeds": [] if greedy_only else list(SAMPLES),
        "sample": None if greedy_only else summarize(cells["sample"], keys, SAMPLES),
        "greedy": summarize(cells["greedy"], keys, (None,))
        if cells["greedy"]
        else None,
    }


def original_batches(root, doc, roster):
    batches = {}
    seeds = (*SAMPLES, None) if doc["mode"] == "both" else (None,)
    for stage in REFERENCES:
        for seed in seeds:
            for i in range(0, IF_N, 32):
                name = f"{stage}-{seed or 'greedy'}-{i:04d}.json"
                batch = document(root / name)
                batches[name] = file_hash(root / name)
                rows = batch.get("cells")
                require(
                    isinstance(rows, list)
                    and ifeval.digest(rows) == batch.get("sha256"),
                    "wrong original B0 batch digest",
                )
                for row, key in zip(rows, roster[i : i + 32], strict=True):
                    require(
                        row.get("stage") == stage
                        and row.get("key") == key
                        and row.get("seed") == seed,
                        "wrong original B0 batch order",
                    )
                    yield row, batches[name]
    require(batches == doc.get("batches"), "wrong B0 batch inventory")


def tallied(trace, totals, changes):
    """Compute the producer totals from every verified row, including zero deltas."""
    for row in records(trace):
        yield row
        # The caller has now checked the strict and first verdicts.
        split = row.get("mode", "greedy")
        counts = totals.setdefault(row.get("stage", "76450"), {}).setdefault(
            split, Counter()
        )
        bits = row["instruction_correct"]
        first = row["first_verdict"]
        for index in row["changed_instructions"]:
            changes.append(
                dict(
                    stage=row.get("stage", "76450"),
                    mode=split,
                    seed=row.get("seed"),
                    key=row["key"],
                    instruction_one_based=index,
                    bit_before=first["instruction_correct"][index - 1],
                    bit_after=bits[index - 1],
                    strict_before=first["correct"],
                    strict_after=all(bits),
                )
            )
        counts.update(
            n=1,
            correct=int(all(bits)),
            original_correct=int(first["correct"]),
            changed_bits=sum(
                a != b for a, b in zip(bits, first["instruction_correct"], strict=True)
            ),
            changed_prompts=int(first["correct"] != all(bits)),
            instructions=len(bits),
            instructions_passed=sum(bits),
        )


def rescore(path, root, protocol, *, base_pair=None):
    """Read the producer's e440 evidence. No generation or full rescoring here."""
    doc = document(path)
    mode = doc.get("mode")
    diagnostic = doc.get("kind") == "DIAGNOSTIC"
    require(
        doc.get("schema") == "ifeval-e440-archive-v1"
        and mode in ("base", "greedy", "both")
        and doc.get("kind") in ("EXPERIMENT", "DIAGNOSTIC")
        and doc.get("diagnostic_only") is diagnostic
        and not path.with_name("failed.json").exists()
        and not path.parent.name.endswith(".pending")
        and not path.resolve().is_relative_to(root.resolve()),
        "wrong e440 archive or diagnostic label",
    )
    key = ifeval.frozen(protocol, path.parent, diagnostic=diagnostic)
    passes = {"base": 1, "greedy": 4, "both": 36}[mode]
    ifeval.receipt(doc, key, passes=passes, directory=path.parent)
    trace = path.with_name("traces.jsonl")
    counts = {"greedy": 541 if mode == "base" else 2164}
    if mode == "both":
        counts["sample"] = 17312
    require(
        file_hash(trace) == doc["traces_sha256"]
        and ifeval.digest(doc.get("counts")) == ifeval.digest(counts),
        "wrong e440 trace bytes or counts",
    )
    selected, totals, changes = {}, {}, []
    rows = tallied(trace, totals, changes)
    if base_pair is not None:
        require(mode == "base" and not diagnostic, "expected formal e456 base")
        decisions = {}
    if mode == "base":
        prior = root / "traces.jsonl"
        require(
            doc.get("source_job") == "76450"
            and doc.get("original_traces_sha256") == file_hash(prior) == BASE_TRACE
            and doc.get("original_summary_sha256")
            == file_hash(root / "summary.json")
            == BASE_SUMMARY
            and doc.get("model_id") == document(root / "summary.json").get("model_id"),
            "wrong 76450 originals",
        )
        correct = 0
        for row, old in zip(rows, records(prior), strict=True):
            answer, bits = ifeval.check_row(row, key, original=old)
            correct += int(all(bits))
            if base_pair is not None:
                decisions[str(row["key"])] = int(all(bits))
            if row["key"] in ifeval.KEYS:
                selected[row["key"], None] = (answer, bits)
        values, literal = ifeval.alternatives(correct, selected, (None,))
        result = dict(
            schema="cascade-ifeval-base-check-1",
            kind=doc["kind"],
            model_id=doc["model_id"],
            n=IF_N,
            correct=correct,
            letter_sensitivity=dict(
                min_correct=min(values),
                max_correct=max(values),
                literal_correct=literal,
            ),
        )
    else:
        require(
            doc.get("original_protocol_sha256")
            == file_hash(root / "protocol.json")
            == GENERATION
            and doc.get("original_runtime_sha256")
            == file_hash(root / "runtime.json")
            == RUNTIME,
            "wrong B0 generation settings",
        )
        config = document(root / "protocol.json")
        roster = config["prompt_keys"]
        campaign = ifeval.digest([config, document(root / "runtime.json")])
        require(
            ifeval.digest(roster) == ROSTER_ID and doc.get("campaign_id") == campaign,
            "wrong frozen B0 roster or campaign",
        )

        def paired():
            for row, (old, batch_digest) in zip(
                rows, original_batches(root, doc, roster), strict=True
            ):
                require(
                    row.get("original_batch_sha256") == batch_digest,
                    "wrong original B0 batch",
                )
                yield row, old

        cells = load_cells(
            paired(), set(roster), expected=key, selected=selected, campaign=campaign
        )
        result = campaign_summary(
            doc["kind"], config["stages"], cells, sorted(roster), mode == "greedy"
        )
        sensitivity(result["greedy"], selected, "greedy", (None,))
        if mode == "both":
            sensitivity(result["sample"], selected, "sample", SAMPLES)
    # The first two DIAGNOSTIC exports predate the producer's totals field.
    require(
        (
            (diagnostic and "totals" not in doc)
            or ifeval.digest(totals) == ifeval.digest(doc.get("totals"))
        )
        and all(
            s["n"] * ifeval.INSTRUCTIONS == s["instructions"] * IF_N
            for stage in totals.values()
            for s in stage.values()
        ),
        "wrong rescored totals or instruction count",
    )
    result["totals"] = totals
    result["changes"] = changes
    result["producer_totals_verified"] = "totals" in doc
    if base_pair is not None:
        base_pair.update(
            if_correct=correct,
            if_pass=decisions,
            eval_evidence={ifeval.ID: key},
            ifeval_letter_pass={
                str(k): ifeval.strict_options(k, *selected[k, None])
                for k in ifeval.KEYS
            },
        )
    result.update(
        {
            k: doc[k]
            for k in (ifeval.ID, ifeval.REPLAY, "traces_sha256", "diagnostic_only")
        }
    )
    return result
