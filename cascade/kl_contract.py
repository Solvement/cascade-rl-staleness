"""Formal dual-domain scoring. Small or single-domain probes remain diagnostic."""
import json
import random
import re
from pathlib import Path

from cascade.eval_assets import read_jsonl
from cascade.provenance import content_id, file_sha256

DOMAINS = ("math", "if")
HOLDOUTS = {
    name.split("/")[-1].split("_")[0]: checksum
    for line in (Path(__file__).resolve().parents[1] / "hpc/data.sha256").read_text().splitlines()
    for checksum, name in [line.split()] if name.endswith("_holdout.jsonl")
}
REQUIRED_IF = {0, 48, 96, 144}


def token_id(rows):
    return content_id([(r["domain"], r["source_row"], r["sample"], r["prompt_token_ids"],
                        r["response_token_ids"]) for r in rows])


def domain_banks(meta, rows):
    """Bind the ordered records of each domain independently of the shared path."""
    source = meta.get("s1_source_id")
    if not isinstance(source, str) or not re.fullmatch("[0-9a-f]{64}", source):
        raise ValueError("Missing S1 execution for KL bank")
    result = {}
    for domain in DOMAINS:
        subset = [r for r in rows if r["domain"] == domain]
        binding = dict(domain=domain, s1_source_id=source, model_id=meta["model_id"],
                       holdout_sha256=meta["sources_sha256"][domain],
                       responses=len(subset), rows_sha256=content_id(subset),
                       token_sha256=token_id(subset))
        result[domain] = dict(binding, bank_id=content_id(binding))
    return result


def require_domains(names):
    if len(names) != 2 or set(names) != set(DOMAINS):
        raise ValueError("Formal bank requires math and if together")


def select_domains(args):
    if not getattr(args, "formal", False):
        if getattr(args, "if_savings", None):
            raise ValueError("Savings mode requires formal scoring")
        return args.domains
    step = args.step
    if step is None or step not in range(0, 145, 16):
        raise ValueError("Require a step on the 16-update evaluation grid")
    reduced = False
    if args.if_savings:
        plan = json.loads(args.if_savings.read_text(encoding="utf-8"))
        required = plan.get("matched_steps")
        if not (plan.get("stage") == "I1" and plan.get("stage1_id") == args.stage1_id and
                plan.get("deadline_risk") is True and
                isinstance(required, list) and required and all(type(s) is int and
                s in range(0, 145, 16) for s in required)):
            raise ValueError("Require the I1 savings decision and all matched crossing checkpoints")
        reduced = step not in REQUIRED_IF.union(required)
    names = args.domains or DOMAINS
    if not (reduced and tuple(names) == ("math",)):
        require_domains(names)
    return names


def check_sources(paths):
    require_domains(paths)
    if {d: file_sha256(Path(p)) for d, p in paths.items()} != HOLDOUTS:
        raise ValueError("Holdout split hash mismatch")


def check_bank(meta, rows, stage1_id):
    check_sources(meta["holdouts"])
    spec = dict(model_id=stage1_id, num_prompts_per_domain=256, responses_per_prompt=4,
                temperature=1., top_p=1., top_k=-1, enable_thinking=False,
                repetition_penalty=1., chat_template=None, max_new_tokens=2048, formal=True)
    if not stage1_id or any(meta.get(k) != v for k, v in spec.items()) or meta.get("sources_sha256") != HOLDOUTS:
        raise ValueError("Formal KL source or generation settings mismatch")
    if token_id(rows) != meta.get("token_sha256"):
        raise ValueError("Bank token hash mismatch")
    expected = {}
    for d, path in meta["holdouts"].items():
        prompts = [r["prompt"] for r in read_jsonl(Path(path))]
        if len(prompts) != 256 or len(set(prompts)) != 256:
            raise ValueError("Require exactly 256 unique prompts per domain")
        rng = random.Random(f"{meta['seed']}:{d}")
        rng.sample(prompts, 256)  # select_prompts consumes this draw before the sorted requests
        for i, prompt in enumerate(prompts):
            seed = rng.randrange(2**31)
            for j in range(4):
                expected[d, i, j] = prompt, seed
    ids = {}
    for r in rows:
        key = r["domain"], r["source_row"], r["sample"]
        tokens = r["prompt_token_ids"]
        response = r["response_token_ids"]
        if (expected.pop(key, None) != (r["prompt"], r["request_seed"]) or
                not tokens or not 0 < len(response) <= 2048 or ids.setdefault(key[:2], tokens) != tokens
                or any(type(t) is not int or t < 0 for t in tokens + response)):
            raise ValueError("Invalid or duplicated token bank row")
    if expected:
        raise ValueError("Incomplete dual-domain bank")
    if meta.get("domain_banks") != domain_banks(meta, rows):
        raise ValueError("KL domain bank belongs to a different S1 execution or has changed")
