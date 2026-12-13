"""Check ordered v3 response banks and their per-token score traces on CPU."""

from hashlib import sha256
import json
import math
import random

from .inputs import document, records, require, sha, string
from .pool import digest
from .s1 import file_hash

HOLDOUTS = {
    "math": "b4ea1efea4420483d60e7d271ea014bd436d06fc2b641bfb05837bd98fbe099c",
    "if": "3c9365280f292412b7e9133d985c2dbf6aa1c63751a396aaa816f949d39ca6c5",
}
ROLES = {"math": "primary", "if": "secondary"}
TOKEN_FIELDS = (
    "domain",
    "source_row",
    "sample",
    "prompt_token_ids",
    "response_token_ids",
)


def check_bindings(ref):
    banks = ref.get("domain_banks")
    require(
        type(ref.get("seed")) is int
        and sha(ref.get("model_id"))
        and sha(ref.get("responses_sha256"))
        and isinstance(banks, dict)
        and banks.keys() == HOLDOUTS.keys(),
        "missing KL domain banks",
    )
    for d, b in banks.items():
        require(
            isinstance(b, dict)
            and sha(b.get("rows_sha256"))
            and sha(b.get("token_sha256")),
            f"missing {d} KL row or token digest",
        )
        binding = dict(
            domain=d,
            model_id=ref["model_id"],
            s1_source_id=ref["s1_source_id"],
            holdout_sha256=HOLDOUTS[d],
            responses=1024,
            rows_sha256=b["rows_sha256"],
            token_sha256=b["token_sha256"],
        )
        require(
            type(b.get("responses")) is int
            and b == dict(binding, bank_id=digest(binding)),
            f"wrong {d} KL domain bank or S1 source",
        )
    for key in ("rows_sha256", "token_sha256"):
        require(banks["math"][key] != banks["if"][key], "duplicated KL domain hashes")


def check_metrics(ref, metrics, proofs):
    require(
        isinstance(proofs, dict)
        and proofs.keys() == metrics.keys()
        and metrics.keys() <= HOLDOUTS.keys(),
        "KL trace domains mismatch",
    )
    for d, m in metrics.items():
        b = ref["domain_banks"][d]
        require(
            isinstance(m, dict)
            and m.get("domain") == d
            and m.get("bank_id") == b["bank_id"]
            and m.get("s1_source_id") == ref["s1_source_id"]
            and m.get("model_id", ref["model_id"]) == ref["model_id"]
            and m.get("n_responses") == b["responses"],
            f"{d} score bank or S1 source ID mismatch",
        )
        require(
            proofs[d]
            == dict(
                rows_sha256=b["rows_sha256"],
                token_sha256=b["token_sha256"],
                metric_sha256=digest(m),
            ),
            f"{d} score differs from KL trace evidence",
        )


def requests(seed, domain):
    rng = random.Random(f"{seed}:{domain}")
    rng.sample(range(256), 256)
    return [rng.randrange(2**31) for _ in range(256)]


def token_row(row):
    return [row[k] for k in TOKEN_FIELDS]


def verify_domain(rows, ref, d, prompts=None):
    """Preserve producer order, including completion order within each prompt."""
    require(len(rows) == 1024, f"{d} incomplete KL response bank")
    seeds = requests(ref["seed"], d)
    seen, roster = set(), {}
    for pos, r in enumerate(rows):
        i, j = r.get("source_row"), r.get("sample")
        p, t = r.get("prompt_token_ids"), r.get("response_token_ids")
        require(
            type(i) is int
            and i == pos // 4
            and type(j) is int
            and 0 <= j < 4
            and (i, j) not in seen
            and r.get("domain") == d
            and type(r.get("request_seed")) is int
            and r["request_seed"] == seeds[i]
            and string(r.get("prompt"))
            and (prompts is None or prompts[i] == r["prompt"])
            and isinstance(p, list)
            and p
            and isinstance(t, list)
            and 0 < len(t) <= 2048
            and all(type(x) is int and x >= 0 for ids in (p, t) for x in ids)
            and roster.setdefault(i, (r["prompt"], p)) == (r["prompt"], p)
            and r.get("s1_source_id", ref["s1_source_id"]) == ref["s1_source_id"]
            and r.get("model_id", ref["model_id"]) == ref["model_id"],
            f"{d} invalid KL row identity or tokens",
        )
        seen.add((i, j))
    require(
        len({v[0] for v in roster.values()}) == 256, f"{d} duplicate holdout prompt"
    )
    hashes = dict(
        rows_sha256=digest(rows), token_sha256=digest([token_row(r) for r in rows])
    )
    require(
        all(ref["domain_banks"][d][k] == v for k, v in hashes.items()),
        f"{d} KL row or token hash mismatch",
    )
    return hashes


def verify_archive(directory, ref, holdouts=None):
    """Read only paths supplied by the local operator, never producer path strings."""
    require(
        document(directory / "reference.json") == ref,
        "standalone KL reference differs from score",
    )
    path = directory / "responses.jsonl"
    require(
        file_hash(path) == ref["responses_sha256"], "KL response byte hash mismatch"
    )
    rows = list(records(path))
    require(
        len(rows) == 2048 and all(r.get("domain") in HOLDOUTS for r in rows),
        "invalid KL response archive",
    )
    for d in HOLDOUTS:
        prompts = None
        if holdouts is not None:
            require(
                file_hash(holdouts[d]) == HOLDOUTS[d], f"{d} holdout file hash mismatch"
            )
            prompts = [r.get("prompt") for r in records(holdouts[d])]
            require(len(prompts) == 256, f"{d} holdout size")
        verify_domain([r for r in rows if r["domain"] == d], ref, d, prompts)
    require(
        digest([token_row(r) for r in rows]) == ref["token_sha256"],
        "KL shared token hash mismatch",
    )


def verify_shared(groups, ref):
    # Sampling and scoring can specify different domain orders. Rebuild both
    # possible original UTF-8 JSONL streams without changing order within a domain.
    for order in (("if", "math"), ("math", "if")):
        raw = sha256()
        rows = [r for d in order for r in groups[d]]
        for row in rows:
            raw.update(
                (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode()
            )
        if raw.hexdigest() == ref["responses_sha256"]:
            require(
                digest([token_row(r) for r in rows]) == ref["token_sha256"],
                "KL shared token hash mismatch",
            )
            return
    raise ValueError("KL score rows do not reconstruct shared response bytes")


def score_proofs(path, ref, metrics, *, baseline):
    """Recheck all denominators and sums before discarding text and token IDs."""
    require(
        metrics.keys() <= HOLDOUTS.keys()
        and (not baseline or metrics.keys() == HOLDOUTS.keys()),
        "invalid KL trace domains",
    )
    groups = {d: [] for d in metrics}
    totals = {d: [] for d in metrics}
    for row in records(path):
        d = row.get("domain")
        require(isinstance(d, str) and d in groups, "unexpected KL trace domain")
        values = row.pop("token_forward_kl_nats", None)
        estimate = row.pop("forward_kl_nats", None)
        require(
            isinstance(values, list)
            and isinstance(row.get("response_token_ids"), list)
            and len(values) == len(row["response_token_ids"])
            and type(estimate) in (int, float)
            and all(type(x) in (int, float) and math.isfinite(x) for x in values)
            and math.fsum(values) == estimate,
            f"{d} KL trace token sum mismatch",
        )
        totals[d].append(estimate)
        groups[d].append(row)
    proofs = {}
    for d, rows in groups.items():
        proof = verify_domain(rows, ref, d)
        m = metrics[d]
        require(
            sum(len(r["response_token_ids"]) for r in rows) == m["n_active_tokens"]
            and math.fsum(totals[d]) == m["forward_kl_nats_sum"],
            f"{d} KL trace aggregate mismatch",
        )
        proofs[d] = dict(proof, metric_sha256=digest(m))
    if baseline:
        verify_shared(groups, ref)
    check_metrics(ref, metrics, proofs)
    return proofs
