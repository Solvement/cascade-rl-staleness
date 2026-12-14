"""Generate an entirely new bank. Every KL phase checks the same context contract."""

from hashlib import sha256
from pathlib import Path
import random
from types import SimpleNamespace

from cascade import continuity as c, kl, kl_contract
from cascade.eval_assets import read_jsonl
from cascade.eval_backend import chat_tokens
from cascade.provenance import file_sha256
from pilot06.inputs import require, SPLITS
from pilot06.scoring import DOMAINS
from . import CAP, CONTEXT, FAILED, PARTIAL, PROTOCOL, SOURCE, WEIGHTS


def module_hashes():
    return {
        p.name: file_sha256(p)
        for p in sorted(Path(__file__).parent.glob("*.py"))
        if not p.name.startswith("test_")
    }


def check_lengths(lengths):
    require(set(lengths) == set(DOMAINS), "dual reference required")
    for domain, values in lengths.items():
        require(
            len(values) == 256
            and all(type(x) is int and 0 < x <= CONTEXT - CAP for x in values),
            "empty, missing or overlong prompt",
        )
        expected = [(167, 4719), (234, 4722)] if domain == "if" else []
        require(
            [(i, n) for i, n in enumerate(values) if n + CAP > 4096] == expected
            and max(values) == (4722 if domain == "if" else 742),
            "unexpected tokenization",
        )


def check_prompts(root, tokenizer):
    lengths = {}
    records = []
    for domain in DOMAINS:
        path = root / "data" / (domain + "_holdout.jsonl")
        require(file_sha256(path) == SPLITS[path.name], "changed reference prompts")
        rng = random.Random("42:" + domain)
        selected = kl.select_prompts(path, 256, rng)
        sizes = []
        for prompt, row in selected:
            require(
                prompt.strip() and "\ufffd" not in prompt, "empty or corrupt prompt"
            )
            ids = chat_tokens(tokenizer, prompt)
            sizes.append(len(ids))
            records.append((domain, row, rng.randrange(2**31), ids))
        lengths[domain] = sizes
    check_lengths(lengths)
    return records, {
        k: dict(n=len(v), max_tokens=max(v), rejected=0) for k, v in lengths.items()
    }


def receipt():
    return dict(
        amendment="e532",
        protocol_id=PROTOCOL,
        s1_source_id=SOURCE,
        weights_sha256=WEIGHTS,
        prior_export=PARTIAL,
        failed_terminal=FAILED,
        code_sha256=module_hashes(),
        max_model_len=CONTEXT,
        max_new_tokens=CAP,
    )


def build_bank(root, dest, b):
    from transformers import AutoTokenizer

    require(
        b["kind"] == "EXPERIMENT"
        and b["protocol_id"] == PROTOCOL
        and b["s1_source_id"] == SOURCE,
        "wrong experiment",
    )
    model = root / "merged"
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    require(
        sha256(tok.chat_template.encode()).hexdigest()
        == "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
        "changed template",
    )
    require(
        c.read(model / "config.json")["max_position_embeddings"] >= CONTEXT,
        "model too short",
    )
    records, stats = check_prompts(root, tok)
    c.publish(
        dest / "e532.json", dict(receipt(), checks=stats, order_id=c.identity(records))
    )
    args = SimpleNamespace(
        model=model,
        output_dir=dest / "samples",
        domains=DOMAINS,
        if_holdout=root / "data/if_holdout.jsonl",
        math_holdout=root / "data/math_holdout.jsonl",
        seed=42,
        max_new_tokens=CAP,
        max_model_len=CONTEXT,
        batch_size=64,
        gpu_memory_utilization=0.85,
        chat_template=None,
        num_prompts=256,
        responses_per_prompt=4,
        formal=False,
    )
    meta = kl.sample_reference(args)
    require(meta["model_id"] == b["model_id"], "different bank policy")
    rows = read_jsonl(args.output_dir / "responses.jsonl")
    require(len(rows) == 2048, "incomplete bank")
    for i, row in enumerate(rows):
        require(
            (
                row["domain"],
                row["source_row"],
                row["request_seed"],
                row["prompt_token_ids"],
            )
            == records[i // 4]
            and row["sample"] == i % 4,
            "prompt tokens, seeds or order changed",
        )
    meta["s1_source_id"] = SOURCE
    meta["domain_banks"] = kl_contract.domain_banks(meta, rows)
    c.publish(
        dest / "reference.json",
        {**meta, **b, "adapter_id": None, "sampling_seed": meta["seed"]},
    )
    verify_bank(root, dest, b)


def verify_bank(root, dest, b):
    d = dest / "samples"
    raw = c.read(d / "reference.json")
    ref = c.read(dest / "reference.json")
    proof = c.read(dest / "e532.json")
    require(all(proof[k] == v for k, v in receipt().items()), "changed e532 receipt")
    fields = dict(
        model=str(root / "merged"),
        model_id=b["model_id"],
        seed=42,
        max_model_len=CONTEXT,
        num_prompts_per_domain=256,
        responses_per_prompt=4,
        max_new_tokens=CAP,
        enable_thinking=False,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        repetition_penalty=1.0,
        formal=False,
        chat_template=None,
        responses_sha256=file_sha256(d / "responses.jsonl"),
        holdouts={n: str(root / f"data/{n}_holdout.jsonl") for n in DOMAINS},
    )
    require(
        all(raw[k] == v for k, v in fields.items())
        and ref["protocol_id"] == b["protocol_id"] == PROTOCOL
        and ref["s1_source_id"] == b["s1_source_id"] == SOURCE
        and ref["model_id"] == b["model_id"]
        and ref["responses_sha256"] == fields["responses_sha256"]
        and ref["max_model_len"] == CONTEXT
        and ref["max_new_tokens"] == CAP
        and ref["sampling_seed"] == 42,
        "wrong bank or context",
    )
    rows = read_jsonl(d / "responses.jsonl")
    require(
        raw["token_sha256"] == kl_contract.token_id(rows) and len(rows) == 2048,
        "corrupt bank",
    )
    require(
        all(
            0 < len(r["prompt_token_ids"]) <= CONTEXT - CAP
            and 0 < len(r["response_token_ids"]) <= CAP
            for r in rows
        ),
        "token limit exceeded",
    )
    kl_contract.check_bank(
        dict(raw, formal=True, s1_source_id=SOURCE, domain_banks=ref["domain_banks"]),
        rows,
        b["model_id"],
    )
    return ref
