"""Score greedy completions on the E0 benchmark panel."""

import argparse
import importlib
import json
import os
import re
import sys
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from cascade.eval_assets import (
    BENCHMARKS, DEFAULT_ASSETS, DEFAULT_MODEL, NLTK_RESOURCES,
    append_jsonl, prepare, read_jsonl, write_json,
)
from cascade.eval_backend import VLLM, add_model_args, chat_tokens, local_model, positive_int
from cascade.eval_contract import FROZEN, read_parts, verify_inputs
from cascade import ifeval_protocol as letters
from cascade.provenance import adapter_id, content_id, file_sha256, model_fingerprint, require_stage1

GSM_NUMBER = re.compile(
    r"^[ \t]*####[ \t]*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)[ \t]*\.?[ \t\r]*$",
    re.M,
)
MMLU_CHOICE = re.compile(r"([A-D])\.?", re.I)


@lru_cache(maxsize=2)
def strict_scorer(assets, benchmark):
    import nltk
    from langdetect import DetectorFactory

    nltk_dir = str(assets / "nltk_data")
    for resource in NLTK_RESOURCES.values():
        nltk.data.find(resource, paths=[nltk_dir])
    if nltk_dir not in nltk.data.path:
        nltk.data.path.insert(0, nltk_dir)
    DetectorFactory.seed = 0
    sys.path.insert(0, str(assets / "scorers"))
    try:
        module = ("instruction_following_eval.evaluation_lib" if benchmark == "ifeval"
                  else "ifbench_evaluation_lib")
        return importlib.import_module(module)
    finally:
        sys.path.pop(0)


def final_answer(response):
    """Keep untagged benchmark text verbatim. Ignore through the final closing marker."""
    _, marker, tail = response.rpartition("</think>")
    return tail.strip() if marker else response


def score_response(benchmark, row, response, assets):
    response = final_answer(response)
    if benchmark in ("ifeval", "ifbench"):
        scorer = strict_scorer(assets, benchmark)
        if benchmark == "ifeval":
            return letters.strict(scorer, row, response)
        example = scorer.InputExample(row["key"], row["instruction_ids"], row["prompt"],
                                      [dict(kwargs) for kwargs in row["kwargs"]])
        result = scorer.test_instruction_following_strict(example, {row["prompt"]: response})
        return {"correct": result.follow_all_instructions,
                "instruction_correct": result.follow_instruction_list}
    if benchmark == "math500":
        from cascade.rewards import score_math

        return {"correct": bool(score_math(response, row["target"]))}
    if benchmark == "gsm8k":
        matches = GSM_NUMBER.findall(response)
        prediction = matches[-1].replace(",", "") if matches else None
        target = Decimal(row["target"].replace(",", ""))
        return {"correct": prediction is not None and Decimal(prediction) == target,
                "prediction": prediction}
    if benchmark == "mmlu_redux":
        match = MMLU_CHOICE.fullmatch(response.strip())
        prediction = match[1].upper() if match else None
        return {"correct": prediction == row["target"], "prediction": prediction}
    raise ValueError(f"Unknown benchmark {benchmark}")


def evaluate(args):
    started = perf_counter()
    assets = args.assets_dir.resolve()
    manifest = json.loads((assets / "manifest.json").read_text(encoding="utf-8"))
    formal = getattr(args, "formal", False)
    twin = getattr(args, "twin", None)
    if args.adapter and "twins" in args.adapter.resolve().parts and not twin:
        raise ValueError("76564 requires the isolated --twin diagnostic")
    if formal and (not args.model or args.step is None or args.limit is not None or args.chat_template):
        raise ValueError("Formal evaluation requires uncropped benchmarks and the native template")
    model = local_model(args)
    continuity = {}
    if formal:
        require_stage1(model, args.stage1_id, args.adapter, args.step)
        from cascade.continuity import evaluation_identity
        continuity = evaluation_identity(args.adapter, args.step)
    template = args.chat_template.read_text(encoding="utf-8") if args.chat_template else None
    datasets = {}
    for benchmark in dict.fromkeys(args.benchmarks):
        path = assets / f"{benchmark}.jsonl"
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != manifest["benchmarks"][benchmark]:
            raise ValueError(f"{path} differs from the prepared asset manifest")
        rows = read_jsonl(path)[:args.limit]
        if not rows:
            raise ValueError(f"No evaluation rows in {path}")
        datasets[benchmark] = (rows, digest)

    baseline = None
    if args.baseline_summary:
        baseline = json.loads(args.baseline_summary.read_text(encoding="utf-8"))
        if formal and (baseline.get("s1_source_id") != os.environ["CASCADE_S1_SOURCE_ID"]
                       or baseline.get("model_id") != args.stage1_id or baseline.get("step") != 0
                       or baseline.get("formal") is not True or baseline.get("adapter_id") is not None
                       or baseline.get("panel_contract_id") != content_id(FROZEN)
                       or baseline.get("panel_complete") is not True
                       or set(baseline.get("metrics", {})) != set(BENCHMARKS)
                       or any(baseline.get(k) != v for k, v in FROZEN["greedy"].items())):
            raise ValueError("Baseline must be the frozen merged S1 step zero")
        for benchmark, (rows, digest) in datasets.items():
            reference = baseline["metrics"].get(benchmark, {})
            if (reference.get("dataset_sha256"), reference.get("n")) != (digest, len(rows)):
                raise ValueError(f"The baseline uses different {benchmark} rows")

    panel = {"panel_role": "diagnostic", "panel_scope": "diagnostic", "panel_complete": False}
    binding, reused = {}, {}
    if twin:
        from cascade.twin_eval import validate
        binding = validate(args, model, manifest, datasets)
        panel.update(binding)
    if formal:
        panel = verify_inputs(args, manifest, datasets, os.environ["CASCADE_S1_SOURCE_ID"])
        binding["s1_source_id"] = os.environ["CASCADE_S1_SOURCE_ID"]
        binding.update(continuity)
    scoring_key = None
    if "ifeval" in datasets:
        if formal or getattr(args, "twin", None):
            scoring_key = letters.require_protocol(assets)
        else:
            scoring_key = letters.identity(letters.protocol(assets))
        if baseline and baseline.get("ifeval_protocol_id") != scoring_key:
            raise ValueError("Mixed IFEval scoring versions")
        if formal and baseline:
            from cascade.ifeval_rescore import verify_evidence
            verify_evidence(baseline, scoring_key)
        panel["ifeval_protocol_id"] = scoring_key
    if getattr(args, "reuse_panel", None):
        if not panel["panel_complete"]:
            raise ValueError("Only a full panel can assemble evaluation parts")
        reused = read_parts(args, datasets, panel, binding["s1_source_id"], adapter_id(args.adapter),
                            score_response, final_answer)
        if continuity and any(any(row.get(k) != v for k, v in continuity.items())
                              for rows, _ in reused.values() for row in rows):
            raise ValueError("Evaluation shard belongs to a different selected attempt")
    if datasets.keys() - reused.keys():
        engine = VLLM(model, args.adapter, max_model_len=args.max_model_len,
                      gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed)
    startup_seconds = perf_counter() - started
    metrics = {}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "traces.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for benchmark, (rows, digest) in datasets.items():
            if benchmark in reused:
                cached, metrics[benchmark] = reused[benchmark]
                for trace in cached:
                    append_jsonl(stream, trace)
                continue
            correct = instruction_correct = instruction_total = 0
            start = perf_counter()
            tokens = 0
            for offset in range(0, len(rows), args.batch_size):
                batch = rows[offset:offset + args.batch_size]
                input_ids = [chat_tokens(engine.tokenizer, row["prompt"], template) for row in batch]
                outputs = engine.generate(input_ids, max_tokens=args.max_new_tokens, temperature=0)
                for row, prompt_ids, output in zip(batch, input_ids, outputs, strict=True):
                    completion, = output.outputs
                    score = score_response(benchmark, row, completion.text, assets)
                    if benchmark == "ifeval":
                        score.update(letters.binding(scoring_key, completion.text))
                    append_jsonl(stream, {**row, **score, **binding, "benchmark": benchmark,
                                         "response": completion.text,
                                         "answer": final_answer(completion.text),
                                         "finish_reason": completion.finish_reason,
                                         "stop_reason": completion.stop_reason,
                                         "prompt_tokens": len(prompt_ids),
                                         "response_tokens": len(completion.token_ids)})
                    correct += score["correct"]
                    tokens += len(completion.token_ids)
                    checks = score.get("instruction_correct", [])
                    instruction_correct += sum(checks)
                    instruction_total += len(checks)
            metrics[benchmark] = {"accuracy": correct / len(rows), "correct": correct,
                                  "seconds": perf_counter() - start, "response_tokens": tokens,
                                  "n": len(rows), "dataset_sha256": digest}
            if instruction_total:
                metrics[benchmark]["instruction_strict_accuracy"] = instruction_correct / instruction_total

    accuracies = [record["accuracy"] for record in metrics.values()]
    summary = {
        **panel, **continuity, "formal": formal and panel["panel_role"] != "partial",
        "traces_sha256": file_sha256(args.output_dir / "traces.jsonl"),
        "step": getattr(args, "step", None), "batch_size": args.batch_size,
        "s1_source_id": os.environ["CASCADE_S1_SOURCE_ID"] if formal else None,
        "schema": "cascade-eval-v2.1", "model_id": content_id(model_fingerprint(model)),
        "startup_seconds": startup_seconds,
        "adapter_id": adapter_id(args.adapter),
        "model": str(model), "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "benchmark_sources": {name: manifest.get("source_revisions", {}).get(name) for name in metrics},
        "max_new_tokens": args.max_new_tokens, "max_model_len": args.max_model_len,
        "seed": args.seed, "temperature": 0, "enable_thinking": False,
        "chat_template": str(args.chat_template) if args.chat_template else None,
        "metrics": metrics,
        "panel": {"mean_accuracy": sum(accuracies) / len(accuracies),
                  "worst_accuracy": min(accuracies)},
    }
    if baseline:
        drops = {name: baseline["metrics"][name]["accuracy"] - record["accuracy"]
                 for name, record in metrics.items()}
        summary["panel"].update(drops=drops, mean_drop=sum(drops.values()) / len(drops),
                                worst_drop=max(drops.values()))
    if scoring_key and len(datasets["ifeval"][0]) == 541:
        from cascade.ifeval_rescore import certify, write_once
        write_once(args.output_dir / "ifeval_protocol.json", letters.protocol(assets))
        summary.update(certify(args.output_dir / "traces.jsonl", assets, scoring_key, "qwen"))
    if twin and binding != validate(args, model, manifest, datasets):
        raise ValueError("Twin inputs changed while evaluating")
    write_json(args.output_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Download pinned benchmarks, scorers, and model assets on CPU.")
    prep.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    model_group = prep.add_mutually_exclusive_group()
    model_group.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model repository.")
    model_group.add_argument("--skip-model", action="store_true", help="Prepare benchmark assets only.")
    prep.add_argument("--revision", help="Hugging Face model revision.")
    prep.add_argument("--tokenizer-only", action="store_true", help="Omit weights for a CPU tokenizer smoke test.")

    run = commands.add_parser("run", help="Generate and score completions with a local vLLM model.")
    add_model_args(run)
    run.add_argument("--formal", action="store_true", help="S1 gate and formal downstream panels")
    run.add_argument("--twin", choices=("Full-1", "Full-2"), help="76564 diagnostic only, step 16")
    run.add_argument("--panel-role", choices=("s1_gate", "cadence", "full", "matched", "partial"),
                     help="A partial run retains provenance but cannot stand in for a completed panel")
    run.add_argument("--reuse-panel", type=Path, action="append",
                     help="Reuse a disjoint, verified S1 gate, two-task cadence or partial directory")
    run.add_argument("--stage1-id", help="Reloaded S1 model_id frozen at merge")
    run.add_argument("--step", type=int, help="0 for S1, downstream update otherwise")
    run.add_argument("--adapter", type=Path,
                     help="Local PEFT adapter checkpoint trained on the supplied model.")
    run.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    run.add_argument("--limit", type=positive_int, help="Evaluate only the first N rows of each benchmark.")
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--baseline-summary", type=Path, help="Compute score drops from a matching baseline.")

    args = parser.parse_args()
    if args.command == "prepare":
        if args.skip_model and (args.revision or args.tokenizer_only):
            parser.error("--revision and --tokenizer-only require a model download")
        result = prepare(args.assets_dir, None if args.skip_model else args.model, args.revision,
                         tokenizer_only=args.tokenizer_only)
    else:
        if args.panel_role and not args.formal:
            parser.error("--panel-role requires --formal")
        result = evaluate(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
