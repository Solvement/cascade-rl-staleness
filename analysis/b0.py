"""Independent B0 campaign summary. Timing outputs are never eligible."""

from itertools import combinations

from .inputs import manifest, records, require, sha, strict_bit, string
from .metrics import IF_N, transitions

# References in tenths of a percentage point.
REFERENCES = {"SFT": 708, "RLHF": 501, "IFRL": 904, "MathRL": 921}
SAMPLES = tuple(range(1101, 1109))


def load_cells(rows, keys):
    cells = {"sample": {}, "greedy": {}}
    for i, row in enumerate(rows, 1):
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
        require(type(row.get("truncated")) is bool, f"row {i}: missing truncation flag")
        cells[mode][address] = (
            strict_bit(row, checks_required=False),
            row["truncated"],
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


def b0(path):
    doc = manifest(path, "cascade-b0-1")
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
    cells = load_cells(records(path.parent / doc["traces"]), set(roster))
    keys = sorted(roster)
    return {
        "kind": doc["kind"],
        "schema": "cascade-b0-report-1",
        "provenance": provenance,
        "sample_seeds": list(SAMPLES),
        "sample": summarize(cells["sample"], keys, SAMPLES),
        "greedy": summarize(cells["greedy"], keys, (None,))
        if cells["greedy"]
        else None,
    }
