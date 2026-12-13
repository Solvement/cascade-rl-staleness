"""Disposable SYNTHETIC records for tests only. No official benchmarks or weights."""

from copy import deepcopy
from functools import cache
from hashlib import sha256
import json
import random
from unittest.mock import patch

from . import panels
from .banks import HOLDOUTS
from .inputs import document


def canonical(data):
    return sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def stream(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def item(name, i):
    prompt = f"SYNTHETIC {name} — {i}"
    if name in ("ifeval", "ifbench"):
        return dict(
            id=str(i), key=i, prompt=prompt, instruction_ids=["a", "b"], kwargs=[{}, {}]
        )
    if name == "mmlu_redux":
        return dict(id=str(i), subject="SYNTHETIC", prompt=prompt, target="A")
    return dict(id=str(i), prompt=prompt, target="42")


@cache
def fixture_contract():
    frozen = deepcopy(panels.FROZEN)
    for name, b in frozen["benchmarks"].items():
        b["sha256"] = sha256(
            stream(item(name, i) for i in range(b["rows"]))
        ).hexdigest()
        frozen["source_revisions"][name] = ["SYNTHETIC", name]
    return frozen


def synthetic_roster():
    """Scope the fake dataset pins to a test. The production CLI has no override."""
    return patch.object(panels, "FROZEN", fixture_contract())


def evaluation(directory, summary, source_id, *, full):
    contract = fixture_contract()
    names = panels.FULL if full else panels.CORE
    rows = []
    for name, n in names.items():
        wins = summary["metrics"].get(name, {}).get("correct", n // 2)
        metric = summary["metrics"][name] = dict(
            n=n,
            correct=wins,
            accuracy=wins / n,
            response_tokens=n,
            dataset_sha256=contract["benchmarks"][name]["sha256"],
        )
        for i in range(n):
            row = dict(
                item(name, i),
                benchmark=name,
                correct=i < wins,
                s1_source_id=source_id,
                response="SYNTHETIC",
                answer="SYNTHETIC",
                response_tokens=1,
            )
            if "key" in row:
                row.update(instruction_correct=[True, i < wins])
                metric["instruction_strict_accuracy"] = (n + wins) / (2 * n)
            rows.append(row)
    data = stream(rows)
    (directory / "traces.jsonl").write_bytes(data)
    acc = [m["accuracy"] for m in summary["metrics"].values()]
    summary.update(
        contract["greedy"],
        panel_complete=full,
        panel_scope="full" if full else "core",
        panel_role="full" if full else "cadence",
        panel_contract_id=canonical(contract),
        stage="S1" if not summary["step"] else "I1",
        s1_source_id=source_id,
        benchmark_sources={k: contract["source_revisions"][k] for k in names},
        traces_sha256=sha256(data).hexdigest(),
        panel=dict(mean_accuracy=sum(acc) / len(acc), worst_accuracy=min(acc)),
    )


@cache
def rows(domain):
    prompts = [f"SYNTHETIC {domain} π{i}" for i in range(256)]
    rng = random.Random(f"42:{domain}")
    rng.sample(prompts, len(prompts))
    result = []
    for i, p in enumerate(prompts):
        seed = rng.randrange(2**31)
        for j in range(4):
            result.append(
                dict(
                    domain=domain,
                    source_row=i,
                    prompt=p,
                    sample=j,
                    request_seed=seed,
                    response="SYNTHETIC",
                    finish_reason="stop",
                    stop_reason=None,
                    prompt_token_ids=[1, i],
                    response_token_ids=[i, j] * (2 if domain == "math" else 1),
                )
            )
    return result


def tokens(selected):
    return canonical(
        [
            [
                r["domain"],
                r["source_row"],
                r["sample"],
                r["prompt_token_ids"],
                r["response_token_ids"],
            ]
            for r in selected
        ]
    )


@cache
def bank_parts(d):
    return dict(
        domain=d,
        rows_sha256=canonical(rows(d)),
        token_sha256=tokens(rows(d)),
        responses=1024,
        holdout_sha256=HOLDOUTS[d],
    )


@cache
def trace(d, step):
    v = step / (4096 if d == "math" else 1024)
    return stream(
        dict(
            r,
            token_forward_kl_nats=[v] * len(r["response_token_ids"]),
            forward_kl_nats=v * len(r["response_token_ids"]),
        )
        for r in rows(d)
    )


@cache
def global_hashes():
    both = rows("if") + rows("math")
    return dict(
        responses_sha256=sha256(stream(both)).hexdigest(), token_sha256=tokens(both)
    )


def kl(directory, summary, source_id):
    ref = summary["reference"]
    ref.update(global_hashes(), s1_source_id=source_id, seed=42, domain_banks={})
    summary.update(s1_source_id=source_id, roles={"math": "primary", "if": "secondary"})
    for d in ("math", "if"):
        b = dict(bank_parts(d), model_id=ref["model_id"], s1_source_id=source_id)
        ref["domain_banks"][d] = dict(b, bank_id=canonical(b))
        summary["metrics"][d].update(
            domain=d, s1_source_id=source_id, bank_id=canonical(b)
        )
    (directory / "traces.jsonl").write_bytes(
        trace("math", summary["step"]) + trace("if", summary["step"])
    )


def archive_protocol(root, source_id):
    """Rebind the disposable JSON and all downstream test IDs together."""
    path = root / "frozen.json"
    p = dict(document(path), s1_source_id=source_id)
    path.write_text(json.dumps(p), encoding="utf-8")
    for path in (root / "SYNTHETIC.json", root / "fake-1" / "run.json"):
        data = dict(document(path), protocol_id=canonical(p))
        path.write_text(json.dumps(data), encoding="utf-8")
