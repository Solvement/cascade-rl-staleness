"""Strict prompt checks and conditional e440 counts. Never generate answers."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from math import isclose
from string import ascii_lowercase

from .common import (
    PANEL,
    check,
    clean,
    digest,
    file_hash,
    hashed,
    lines,
    match,
    number,
    read,
)


CORE = {"ifeval": 541, "math500": 500}
HOLDOUTS = {
    "math": "b4ea1efea4420483d60e7d271ea014bd436d06fc2b641bfb05837bd98fbe099c",
    "if": "3c9365280f292412b7e9133d985c2dbf6aa1c63751a396aaa816f949d39ca6c5",
}
FULL = {**CORE, "ifbench": 300, "gsm8k": 1319, "mmlu_redux": 300}
ROSTERS = {
    "ifeval": "e3da06a7d2b707305ffd8954407909e7a1a8aa7382bd4c0848fb5ab5ebcb20d3",
    "math500": "ad19fd0b54d41f6cfc133ca2053e94a169f4eb07df6d1702e97e1fd9ebcf44bd",
    "ifbench": "095e2ebae89e40421eb548c22f225245a4b77935cc9596a18459119724bfd7bf",
    "gsm8k": "33d45eb4be20d8756dde552f24722d49498fe59bddae7ccce07e34ee6aa53550",
    "mmlu_redux": "36f435927af95e138595a649bff45b8ac99a77db128b7b56eb07345137a93227",
}
PAIRS = tuple(product(ascii_lowercase, repeat=2))
FROZEN = PAIRS.index(("t", "v"))
KEYS = {1122: (1, 4, "t", "#"), 1129: (0, 6, "v", "!")}


def scorer(record, plan):
    """Check the e440 draw and pilot's pinned e456 protocol."""
    check(
        digest(record, ascii=False) == plan["ifeval_protocol_id"], "wrong scorer digest"
    )
    revision = "4f8b1d34ffe4f6440b4ed5a14af16b22699e8546"
    match(
        record,
        dict(
            schema="cascade-ifeval-e440-v1",
            google_revision=revision,
            rule_sha256="e4ca5ed25d2b69d2568be3a3746f48d328ceab14fd76da7a7a5131df583f8af8",
            draws_sha256="ee72239b9c2178ec7df32f87d6d1d5e1bf1100d3609addceb4d5842f1ec58686",
            langdetect_seed=0,
        ),
    )
    draws = record["draws"]
    check(len(draws) == 2, "wrong draw count")
    for draw, (key, pos, choice) in zip(draws, [(1122, 20, "t"), (1129, 23, "V")]):
        match(
            draw,
            dict(
                key=key,
                prompt_position_one_based=pos,
                instruction_position_one_based=KEYS[key][0] + 1,
                raw_choice=choice,
                letter=choice.lower(),
                sha256=sha256(f"{revision}|{key}".encode("ascii")).hexdigest(),
            ),
        )
    if not plan["synthetic"]:
        match(
            record,
            dict(
                roster_sha256=ROSTERS["ifeval"],
                system="Linux",
                implementation="CPython",
            ),
        )


def spread(values):
    return dict(
        frozen=values[FROZEN],
        min=min(values[:-1]),
        max=max(values[:-1]),
        literal=values[-1],
    )


def strict(row):
    bits = row["instruction_correct"]
    check(
        isinstance(bits, list)
        and bits
        and all(type(b) is bool for b in bits)
        and all(bits) is row["correct"]
        and len(bits) == len(row["instruction_ids"]),
        "wrong strict instruction bits",
    )
    return bits


def options(row, bits):
    idx, n, letter, symbol = KEYS[row["key"]]
    text = row["answer"].lower()
    check(
        len(bits) == 2 and bits[idx] is (text.count(letter) >= n),
        "wrong frozen letter decision",
    )
    return {
        c: int(bits[1 - idx] and text.count(c) >= n) for c in ascii_lowercase + symbol
    }


def roster_field(name, row):
    fields = ("id", "prompt", "target")
    if name in ("ifeval", "ifbench"):
        fields = ("id", "key", "prompt", "instruction_ids", "kwargs")
    if name == "mmlu_redux":
        fields = ("id", "subject", "prompt", "target")
    return (
        json.dumps({k: row[k] for k in fields}, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode()


@dataclass
class Panel:
    counts: dict
    scores: dict
    alternatives: list
    trace: str
    adapter: str | None
    summary_id: str

    def public(self):
        return dict(
            correct=self.counts,
            n={name: FULL[name] for name in self.counts},
            traces_sha256=self.trace,
            if_correct_sensitivity=spread(self.alternatives),
        )


def panel(directory, plan, identity, step, reference=None):
    allowed = plan["eval_steps"][1:] if identity["stage"] == "I1" else (0,)
    check(type(step) is int and step in allowed, "off-protocol panel step")
    summary = read(directory / "summary.json")
    clean(summary)
    score_id = plan["ifeval_protocol_id"]
    trace = directory / "traces.jsonl"
    fingerprint = file_hash(trace)
    header = dict(identity, step=step, ifeval_protocol_id=score_id)
    match(summary, dict(header, traces_sha256=fingerprint))
    endpoint = step in (0, 144)
    match(
        summary,
        dict(
            temperature=0,
            enable_thinking=False,
            max_new_tokens=2048,
            decode_seed=42,
            pilot_complete=True,
            panel_complete=endpoint,
            panel_scope="full" if endpoint else "core",
            panel_role="endpoint" if endpoint else "cadence",
            formal=False,
        ),
    )
    adapter = summary.get("adapter_id")
    check(hashed(adapter) if step else adapter is None, "wrong evaluation adapter")
    match(
        summary["ifeval_replay"],
        dict(
            schema="ifeval-replay-e440-v1",
            prompts=541,
            instructions=834,
            traces_sha256=fingerprint,
            ifeval_protocol_id=score_id,
        ),
    )
    scorer(read(directory / "ifeval_protocol.json"), plan)
    if not plan["synthetic"]:
        match(summary, dict(panel_contract_id=PANEL))
    metrics = summary["metrics"]
    expected = FULL if step in (0, 144) else CORE
    check(metrics.keys() == expected.keys(), "incomplete or unexpected panel")
    hashes = {name: sha256() for name in expected}
    scores = {name: {} for name in expected}
    choices = {}
    instructions = 0
    for row in lines(trace):
        clean(row)
        name = row["benchmark"]
        check(
            name in expected and type(row["correct"]) is bool,
            "unknown task or wrong verdict",
        )
        match(row, dict(header, adapter_id=adapter), optional=True)
        key = row["id"]
        check(
            isinstance(key, str) and key and key not in scores[name],
            "duplicate or missing prompt id",
        )
        hashes[name].update(roster_field(name, row))
        scores[name][key] = int(row["correct"])
        if name == "ifeval":
            response = row["response"]
            _, marker, tail = response.rpartition("</think>")
            match(
                row,
                dict(
                    ifeval_protocol_id=score_id,
                    raw_response_sha256=sha256(response.encode()).hexdigest(),
                    answer=tail.strip() if marker else response,
                ),
            )
            check(
                type(row["key"]) is int and key == str(row["key"]),
                "IFEval key mismatch",
            )
            bits = strict(row)
            instructions += len(bits)
            if row["key"] in KEYS:
                choices[row["key"]] = options(row, bits)
        elif name == "ifbench":
            strict(row)
    check(
        instructions == 834 and choices.keys() == KEYS.keys(), "missing IFEval coverage"
    )
    counts = {}
    for name, n in expected.items():
        metric = metrics[name]
        counts[name] = sum(scores[name].values())
        actual = hashes[name].hexdigest()
        match(metric, dict(n=n, correct=counts[name], dataset_sha256=actual))
        check(
            len(scores[name]) == n
            and number(metric["accuracy"])
            and isclose(metric["accuracy"], counts[name] / n),
            "panel total mismatch",
        )
        if not plan["synthetic"]:
            check(actual == ROSTERS[name], "wrong frozen evaluation roster")
        if reference:
            check(
                list(scores[name]) == list(reference.scores[name]),
                "different ordered evaluation IDs",
            )
    rest = counts["ifeval"] - sum(scores["ifeval"][str(k)] for k in KEYS)
    variants = [
        rest + choices[1122][a] + choices[1129][b] for a, b in (*PAIRS, ("#", "!"))
    ]
    check(variants[FROZEN] == counts["ifeval"], "frozen result mismatch")
    return Panel(counts, scores, variants, fingerprint, adapter, digest(summary))


def kl(directory, identity, step, adapter, reference):
    raw = read(directory / "kl.json")
    clean(raw)
    ref_file = directory.parents[2] / "bank" / "reference.json"
    ref = read(ref_file)
    clean(ref)
    keys = ("pilot", "kind", "synthetic", "model_id", "protocol_id", "s1_source_id")
    match(ref, {k: identity[k] for k in keys})
    if step == 0:
        match(ref, identity)
    match(
        ref, dict(sampling_seed=42, num_prompts_per_domain=256, responses_per_prompt=4)
    )
    match(
        raw,
        dict(
            identity,
            step=step,
            adapter_id=adapter,
            scope="dual",
            formal=False,
            estimator="exact",
            bank_reference_sha256=file_hash(ref_file),
        ),
    )
    metrics = raw["metrics"]
    check(metrics.keys() == {"math", "if"}, "two KL domains required")
    if not identity["synthetic"]:
        native = raw["reference"]
        check(
            native == read(ref_file.parent / "samples/reference.json")
            and native["responses_sha256"] == ref["responses_sha256"]
            and raw["traces_sha256"]
            == read(directory / "terminal.json")["files"]["kl/traces.jsonl"],
            "KL trace or reference mismatch",
        )
        if step == 0:
            check(
                ref["responses_sha256"]
                == read(ref_file.parent / "terminal.json")["files"][
                    "samples/responses.jsonl"
                ],
                "KL bank responses mismatch",
            )
        match(
            native,
            dict(
                formal=False,
                schema_version=3,
                seed=42,
                model_id=identity["model_id"],
                sources_sha256=HOLDOUTS,
                token_sha256=ref["token_sha256"],
            ),
        )
    result = {}
    for name, m in metrics.items():
        match(
            m,
            dict(domain=name, s1_source_id=identity["s1_source_id"], n_responses=1024),
        )
        bank, tokens = m["bank_id"], m["n_active_tokens"]
        if not identity["synthetic"]:
            check(
                tokens
                == ref["timing"][name]["active_tokens"]
                == raw["timing"][name]["active_tokens"],
                "KL active token evidence mismatch",
            )
        binding = ref["domain_banks"][name]
        match(
            binding,
            dict(
                domain=name,
                s1_source_id=identity["s1_source_id"],
                model_id=identity["model_id"],
                responses=1024,
                bank_id=bank,
                holdout_sha256=HOLDOUTS[name],
            ),
        )
        check(
            digest({k: v for k, v in binding.items() if k != "bank_id"}) == bank
            and hashed(binding["rows_sha256"])
            and hashed(binding["token_sha256"]),
            "KL domain bank digest mismatch",
        )
        total, average = m["forward_kl_nats_sum"], m["forward_kl_nats_per_active_token"]
        check(
            hashed(bank)
            and type(tokens) is int
            and tokens > 0
            and number(total)
            and number(average)
            and isclose(average, total / tokens, abs_tol=1e-12),
            "invalid KL bank, count or units",
        )
        if step == 0:
            check(total == average == 0, "nonzero S1 self KL")
        else:
            check(
                reference
                and reference[name]["bank_id"] == bank
                and reference[name]["n_active_tokens"] == tokens,
                "KL bank or denominator changed",
            )
        result[name] = {
            k: m[k]
            for k in (
                "bank_id",
                "n_active_tokens",
                "n_responses",
                "forward_kl_nats_sum",
                "forward_kl_nats_per_active_token",
            )
        }
    check(
        result["math"]["bank_id"] != result["if"]["bank_id"],
        "shared KL bank across domains",
    )
    return result
