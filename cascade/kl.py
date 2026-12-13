"""Measure forward KL on a reusable response bank sampled from merged stage 1."""

import argparse
import json
import math
import os
import random
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from cascade.eval_assets import append_jsonl, read_jsonl, write_json
from cascade.eval_backend import VLLM, add_model_args, chat_tokens, local_model, positive_int
from cascade.provenance import adapter_id, content_id, model_fingerprint, require_stage1
from cascade import kl_contract as contract
from cascade.eval_timing import Phase

DOMAINS = ("if", "math")


def bank_digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def select_prompts(path, count, rng):
    unique = {}
    for index, row in enumerate(read_jsonl(path)):
        prompt = row["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Expected a plain user prompt in {path}, row {index}")
        unique.setdefault(prompt, index)
    if len(unique) < count:
        raise ValueError(f"{path} contains {len(unique)} distinct prompts, need {count}")
    return sorted(rng.sample(list(unique.items()), count), key=lambda pair: pair[1])


def sample_reference(args):
    load = Phase("cuda")
    model = local_model(args)
    formal = getattr(args, "formal", False)
    fingerprint = model_fingerprint(model)
    source_id = content_id(fingerprint)
    if formal:
        require_stage1(model, args.stage1_id, fingerprint=fingerprint)
        if (args.num_prompts, args.responses_per_prompt, args.max_new_tokens, args.chat_template) != (256, 4, 2048, None):
            raise ValueError("Formal KL requires 256 prompts x 4 responses, default template and 2048 tokens")
        contract.require_domains(args.domains)
    template = args.chat_template.read_text(encoding="utf-8") if args.chat_template else None
    holdouts = {"if": args.if_holdout, "math": args.math_holdout}
    paths = {domain: holdouts[domain].resolve() for domain in dict.fromkeys(args.domains)}
    if formal:
        contract.check_sources(paths)
    domains = {}
    for domain, path in paths.items():
        rng = random.Random(f"{args.seed}:{domain}")
        prompts = select_prompts(path, args.num_prompts, rng)
        domains[domain] = [(prompt, index, rng.randrange(2**31)) for prompt, index in prompts]
    engine = VLLM(model, None, max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed)

    phases = {"startup": load.end()}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    bank = args.output_dir / "responses.jsonl"
    with bank.open("w", encoding="utf-8", newline="\n") as stream:
        for domain, prompts in domains.items():
            clock = Phase("cuda")
            active = 0
            for offset in range(0, len(prompts), args.batch_size):
                batch = prompts[offset:offset + args.batch_size]
                token_ids = [chat_tokens(engine.tokenizer, prompt, template) for prompt, _, _ in batch]
                seeds = [seed for _, _, seed in batch]
                outputs = engine.generate(token_ids, max_tokens=args.max_new_tokens, temperature=1.0,
                                          n=args.responses_per_prompt, seeds=seeds)
                for (prompt, index, seed), ids, output in zip(batch, token_ids, outputs, strict=True):
                    if sorted(item.index for item in output.outputs) != list(range(args.responses_per_prompt)):
                        raise RuntimeError("vLLM returned an incomplete set of stage-1 responses")
                    for completion in output.outputs:
                        if not completion.token_ids:
                            raise RuntimeError("vLLM returned an empty stage-1 token sequence")
                        active += len(completion.token_ids)
                        append_jsonl(stream, {
                            "domain": domain, "source_row": index, "prompt": prompt,
                            "sample": completion.index, "request_seed": seed,
                            "response": completion.text, "finish_reason": completion.finish_reason,
                            "stop_reason": completion.stop_reason, "prompt_token_ids": ids,
                            "response_token_ids": list(completion.token_ids),
                        })
            stream.flush()
            phases[domain] = clock.end(active)
    rows = read_jsonl(bank)
    metadata = {
        "schema_version": 3, "model": str(model), "model_id": source_id,
        "formal": formal, "timing": phases, "token_sha256": contract.token_id(rows),
        "sources_sha256": {name: bank_digest(path) for name, path in paths.items()},
        "chat_template": str(args.chat_template) if args.chat_template else None,
        "enable_thinking": False, "temperature": 1.0, "top_p": 1.0, "top_k": -1,
        "repetition_penalty": 1.0, "seed": args.seed,
        "max_model_len": args.max_model_len, "max_new_tokens": args.max_new_tokens,
        "num_prompts_per_domain": args.num_prompts, "responses_per_prompt": args.responses_per_prompt,
        "holdouts": {name: str(path) for name, path in paths.items()},
        "responses_sha256": bank_digest(bank),
    }
    if formal:
        metadata["s1_source_id"] = os.environ["CASCADE_S1_SOURCE_ID"]
        metadata["domain_banks"] = contract.domain_banks(metadata, rows)
        contract.check_bank(metadata, rows, args.stage1_id)
    write_json(args.output_dir / "reference.json", metadata)
    return metadata


def score_checkpoint(args):
    started = perf_counter()
    from cascade.eval_kl import TransformersPolicy
    import torch

    metadata = json.loads((args.reference_dir / "reference.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 3:
        raise ValueError("Use cascade.kl sample with the merged stage-1 model to build a v3 bank")
    bank = args.reference_dir / "responses.jsonl"
    if bank_digest(bank) != metadata["responses_sha256"]:
        raise ValueError("The stage-1 response bank differs from its metadata")
    formal = getattr(args, "formal", False)
    domains = dict.fromkeys(contract.select_domains(args) or metadata["holdouts"])
    if missing := domains.keys() - metadata["holdouts"].keys():
        raise ValueError(f"Domains absent from the response bank: {', '.join(sorted(missing))}")
    all_rows = read_jsonl(bank)
    if formal:
        contract.check_bank(metadata, all_rows, args.stage1_id)
    rows = [row for row in all_rows if row["domain"] in domains]
    expected = metadata["num_prompts_per_domain"] * metadata["responses_per_prompt"]
    if not domains or any(sum(row["domain"] == domain for row in rows) != expected for domain in domains):
        raise ValueError("Wrong number of responses per domain in the stage-1 bank")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = Path(metadata["model"])
    fingerprint = model_fingerprint(model)
    continuity = {}
    if formal:
        require_stage1(model, args.stage1_id, args.current_adapter, args.step, fingerprint)
        from cascade.continuity import evaluation_identity
        continuity = evaluation_identity(args.current_adapter, args.step)
        if metadata.get("s1_source_id") != os.environ["CASCADE_S1_SOURCE_ID"]:
            raise ValueError("KL bank belongs to a different S1 execution")
        if args.current_adapter:
            run = json.loads((args.current_adapter.parent / "run.json").read_bytes())
            if (run.get("s1_source_id") != metadata["s1_source_id"] or run.get("model_id") != args.stage1_id
                    or (args.if_savings and run.get("stage") != "I1")):
                raise ValueError("Wrong S1 execution or savings stage in KL adapter run")
    if content_id(fingerprint) != metadata["model_id"]:
        raise ValueError("Frozen model differs from the sampled checkpoint")
    load = Phase(device)
    policy = TransformersPolicy(model, device, args.current_adapter)
    phases = {"startup": load.end()}
    ready = perf_counter()
    estimates = {domain: [] for domain in domains}
    active_tokens = dict.fromkeys(domains, 0)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "traces.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for domain in domains:
            clock = Phase(device)
            for row in (item for item in rows if item["domain"] == domain):
                token_scores = policy.paired_scores(row, args.logit_chunk_size)
                if len(token_scores) != len(row["response_token_ids"]) or not all(map(math.isfinite, token_scores)):
                    raise RuntimeError("Missing or non-finite KL token values")
                estimate = math.fsum(token_scores)
                estimates[row["domain"]].append(estimate)
                active_tokens[row["domain"]] += len(token_scores)
                append_jsonl(stream, {**row, "token_forward_kl_nats": token_scores, "forward_kl_nats": estimate})
            stream.flush()
            phases[domain] = clock.end(active_tokens[domain])
    metrics = {}
    for domain, values in estimates.items():
        total = math.fsum(values)
        metrics[domain] = {
            "forward_kl_nats_sum": total,
            "forward_kl_nats_per_active_token": total / active_tokens[domain],
            "forward_kl_nats_per_response": total / len(values),
            "n_active_tokens": active_tokens[domain], "n_responses": len(values),
        }
        if formal:
            metrics[domain].update(domain=domain, s1_source_id=metadata["s1_source_id"],
                                   bank_id=metadata["domain_banks"][domain]["bank_id"])
    summary = {
        **continuity, "schema": "cascade-kl-v2.1", "adapter_id": adapter_id(args.current_adapter),
        "startup_seconds": ready - started, "scoring_seconds": perf_counter() - ready,
        "reference": metadata, "timing": phases, "formal": formal,
        "s1_source_id": metadata["s1_source_id"] if formal else None,
        "scope": ("dual" if "if" in domains else "i1_savings") if formal else "diagnostic",
        "step": getattr(args, "step", None), "roles": {"math": "primary", "if": "secondary"},
        "savings_sha256": bank_digest(args.if_savings) if getattr(args, "if_savings", None) else None,
        "current_adapter": str(args.current_adapter.resolve()) if args.current_adapter else None,
        "estimator": "exact", "logit_chunk_size": args.logit_chunk_size,
        "metrics": metrics,
    }
    write_json(args.output_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample", help="Build one reusable stage-1 response bank.")
    add_model_args(sample, require_model=True)
    sample.add_argument("--if-holdout", type=Path, default=Path("data/if_holdout.jsonl"))
    sample.add_argument("--math-holdout", type=Path, default=Path("data/math_holdout.jsonl"))
    sample.add_argument("--domains", choices=DOMAINS, nargs="+", default=DOMAINS)
    sample.add_argument("--num-prompts", type=positive_int, default=256, help="Prompt count per domain.")
    sample.add_argument("--responses-per-prompt", type=positive_int, default=4)
    sample.add_argument("--output-dir", type=Path, required=True)

    score = commands.add_parser("score", help="Score fixed stage-1 responses under a current checkpoint.")
    score.add_argument("--current-adapter", type=Path, help="Fresh stage-2 LoRA trained on merged stage 1.")
    score.add_argument("--domains", choices=DOMAINS, nargs="+", help="Defaults to every domain in the bank.")
    score.add_argument("--logit-chunk-size", type=positive_int, default=128)
    score.add_argument("--device", help="PyTorch device, defaults to CUDA when available.")
    score.add_argument("--reference-dir", required=True, type=Path)
    score.add_argument("--output-dir", type=Path, required=True)
    for command in (sample, score):
        command.add_argument("--formal", action="store_true", help="Enforce the frozen dual-domain protocol")
        command.add_argument("--stage1-id", help="Frozen model_id from the reloaded S1 gate")
    score.add_argument("--step", type=int)
    score.add_argument("--if-savings", type=Path, help="I1 decision JSON with matched crossing steps")
    args = parser.parse_args()
    result = sample_reference(args) if args.command == "sample" else score_checkpoint(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
