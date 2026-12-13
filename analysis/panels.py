"""35fa992 panel contract. Verify observed coverage independently of the role label."""

import json
from hashlib import sha256
from pathlib import Path

from .inputs import document, require, sha
from .pool import digest

FROZEN = document(Path(__file__).with_name("formal_panel.json"))
require(
    digest(FROZEN)
    == "0e6b224a828923e7cbfadf865d8c1a85281f6a54db1324109a14878fda555602",
    "corrupt pinned panel contract",
)
CORE = {"ifeval": 541, "math500": 500}
FULL = {**CORE, "ifbench": 300, "gsm8k": 1319, "mmlu_redux": 300}
ENDS = {"S1": 0, "P1": 48, "I1": 144, "I2": 144, "R": 144}


def scope(benchmarks, step, stage=None):
    require(isinstance(benchmarks, dict), "missing evaluation benchmarks")
    stage = stage or ("S1" if step == 0 else "I1")
    require(
        type(step) is int
        and isinstance(stage, str)
        and stage in ENDS
        and 0 <= step <= ENDS[stage]
        and step % 16 == 0
        and (step == 0) == (stage == "S1"),
        "diagnostic or invalid panel stage/step",
    )
    if benchmarks.keys() == FULL.keys():
        return "full"
    require(
        step < ENDS[stage] and benchmarks.keys() == CORE.keys(),
        "incomplete formal evaluation panel",
    )
    return "core"


def check_header(meta, benchmarks, step, stage, *, gate=False):
    require("fixture" not in meta, "fixture cannot authorize a formal panel")
    if gate and meta.get("panel_role") == "s1_gate":
        require(
            stage == "S1"
            and type(step) is int
            and step == 0
            and isinstance(benchmarks, dict)
            and benchmarks.keys() == {"ifeval"},
            "wrong S1 gate-only panel",
        )
        label = "s1_gate"
        roles = (label,)
    else:
        label = scope(benchmarks, step, stage)
        roles = ("full", "matched") if label == "full" else ("cadence",)
    require(
        meta.get("formal") is True
        and meta.get("panel_scope") == label
        and meta.get("panel_role") in roles
        and meta.get("panel_complete") is (label == "full")
        and meta.get("stage") == stage
        and meta.get("panel_contract_id") == digest(FROZEN)
        and sha(meta.get("traces_sha256")),
        "diagnostic or wrong formal panel scope, role, stage or contract",
    )
    require(
        all(
            k in meta and type(meta[k]) is type(v) and meta[k] == v
            for k, v in FROZEN["greedy"].items()
        ),
        "wrong formal panel decoding",
    )
    require(
        meta.get("benchmark_sources")
        == {k: FROZEN["source_revisions"][k] for k in benchmarks},
        "wrong evaluation benchmark sources",
    )
    for name, row in benchmarks.items():
        require(
            isinstance(row, dict)
            and row.get("dataset_sha256") == FROZEN["benchmarks"][name]["sha256"],
            f"{name} panel dataset differs from frozen roster",
        )
    return label


def header(meta):
    return {
        k: meta[k]
        for k in (
            "panel_scope",
            "panel_role",
            "panel_complete",
            "panel_contract_id",
            "stage",
            "traces_sha256",
            "benchmark_sources",
            *FROZEN["greedy"],
        )
    }


class Roster:
    """Rebuild each prepared JSONL from the ordered input fields in evaluation traces."""

    def __init__(self, names):
        self.data = {key: sha256() for key in names}
        self.tokens = dict.fromkeys(names, 0)

    def add(self, name, row):
        fields = ("id", "prompt", "target")
        if name in ("ifeval", "ifbench"):
            fields = ("id", "key", "prompt", "instruction_ids", "kwargs")
        elif name == "mmlu_redux":
            fields = ("id", "subject", "prompt", "target")
        require(
            all(k in row for k in fields)
            and isinstance(row.get("response"), str)
            and type(row.get("response_tokens")) is int
            and 0 <= row["response_tokens"] <= 2048,
            f"incomplete {name} evaluation trace",
        )
        self.tokens[name] += row["response_tokens"]
        raw = json.dumps(
            {k: row[k] for k in fields}, ensure_ascii=False, allow_nan=False
        )
        self.data[name].update((raw + "\n").encode())

    def check(self, name, metric):
        require(
            self.data[name].hexdigest() == metric["dataset_sha256"]
            and type(metric.get("response_tokens")) is int
            and metric["response_tokens"] == self.tokens[name]
            and (
                "reused_traces_sha256" not in metric
                or sha(metric["reused_traces_sha256"])
            ),
            f"{name} panel roster or response token mismatch",
        )
