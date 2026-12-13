"""Full, resumable B0 strict IFEval producer. No submission or weight download commands."""

import argparse
import json
import os
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from filelock import FileLock

from cascade import b0
from cascade.eval_timing import Phase
from cascade.b0_assets import (
    PINS, SEEDS, STAGES, canonical, check_weights, fingerprint, load_assets, model_dir,
    prepare_metadata, requests_for, require,
)

DEFAULT_ROOT = Path("artifacts/raw/b0-scored")
DEFAULT_EVAL = Path("artifacts/raw/eval")


def passes(mode):
    if mode == "both":
        return (*SEEDS, None)
    if mode == "sample":
        return SEEDS
    require(mode == "greedy", "Unknown B0 mode")
    return (None,)


def sampling(seed, limit):
    require(seed is None or type(seed) is int and seed in SEEDS, "Invalid B0 seed")
    return dict(n=1, seed=seed, temperature=0.0 if seed is None else 0.6,
                top_p=1.0 if seed is None else 0.95, top_k=-1, max_tokens=limit,
                ignore_eos=False, stop=[], stop_token_ids=[])


def strict_decision(scorer, row, answer):
    # Do not call evaluate.final_answer again. NVIDIA strips through the first closing tag.
    example = scorer.InputExample(row["key"], row["instruction_ids"], row["prompt"],
                                  [dict(kwargs) for kwargs in row["kwargs"]])
    result = scorer.test_instruction_following_strict(example, {row["prompt"]: answer})
    bits = result.follow_instruction_list
    require(len(bits) == len(row["instruction_ids"]) > 0 and all(type(bit) is bool for bit in bits)
            and result.follow_all_instructions is all(bits), "Invalid strict checker verdict")
    return {"correct": result.follow_all_instructions, "instruction_correct": bits}


def fix_native_eos(engine):
    # v0.8.5 V0 calls update_from_generation_config even with generation_config="vllm".
    # SFT's bundled generation_config would add the PAD token as a second stop ID.
    backend = engine.llm_engine
    require(backend.input_preprocessor.get_eos_token_id(None) == b0.EOS, "Unexpected engine EOS")
    backend.generation_config_fields = {"eos_token_id": b0.EOS}


def start_stage(root, stage, requests):
    path = model_dir(root, stage)
    check_weights(path, PINS["stages"][stage]["shards"])
    engine, params, settings = b0.make_engine(path)
    fix_native_eos(engine)
    require(requests_for(stage, engine.get_tokenizer(), path, requests) == requests,
            "Engine and prepared prompt tokens differ")
    require(settings["kv_cache_token_capacity"] >= b0.CONTEXT, "Insufficient KV cache")
    return engine, params, {**settings, "vllm": b0.ENGINE_VERSION, "torch": version("torch"),
                            "backend": "V0", "generation_config_fields": {"eos_token_id": b0.EOS}}


def synthetic_outputs(rows, seed):
    """Explicitly synthetic CPU fixture, including sentinel text which never reaches the checker."""
    for row in rows:
        suffix = "Hello." if (row["key"] + (seed or 0)) % 2 else "A short synthetic answer."
        text = f"synthetic {seed}</think> {suffix}<|im_end|>ignored"
        yield SimpleNamespace(text=text, token_ids=[42, b0.EOS], finish_reason="stop", stop_reason=None)


def generate(rows, seed, engine, params):
    specs = [sampling(seed, row["max_new_tokens"]) for row in rows]
    if engine is None:
        return list(synthetic_outputs(rows, seed)), specs
    inputs = [{"prompt_token_ids": row["prompt_token_ids"]} for row in rows]
    options = [params(**spec) for spec in specs]
    resolved = []
    for option in options:
        # Match the copy that V0 makes internally, including any effective stop IDs.
        effective = option.clone()
        effective.update_from_generation_config(engine.llm_engine.generation_config_fields, b0.EOS)
        require(effective.all_stop_token_ids == {b0.EOS}, "Unexpected stop tokens")
        resolved.append(b0.resolved_params(effective))
    outputs = engine.generate(inputs, options, use_tqdm=False)
    require([list(out.prompt_token_ids) for out in outputs] == [r["prompt_token_ids"] for r in rows]
            and all(out.finished and len(out.outputs) == 1 for out in outputs),
            "Missing, reordered or incomplete vLLM outputs")
    return [out.outputs[0] for out in outputs], resolved


def address(stage, row, seed, kind, campaign_id):
    return {
        "kind": kind, "timing_only": False, "campaign_id": campaign_id,
        "stage": stage, "key": row["key"], "revision": b0.MODEL_REVISION,
        "model_folder": PINS["stages"][stage]["folder"],
        "mode": "greedy" if seed is None else "sample", "seed": seed,
        "prompt_sha256": fingerprint(row), "prompt_tokens": len(row["prompt_token_ids"]),
        "max_new_tokens": row["max_new_tokens"],
    }


def score_batch(stage, rows, seed, scorer, kind, campaign_id, engine=None, params=None):
    require((engine is None) == (kind == "SYNTHETIC"), "Mock and production cannot mix")
    outputs, resolved = generate(rows, seed, engine, params)
    cells = []
    for row, completion, defaults in zip(rows, outputs, resolved, strict=True):
        parsed = b0.response_for_checker(completion.text)
        ids = list(completion.token_ids)
        cells.append({
            **address(stage, row, seed, kind, campaign_id), **parsed,
            **strict_decision(scorer, row, parsed["response"]),
            "raw_response": completion.text, "response_token_ids": ids, "response_tokens": len(ids),
            "finish_reason": completion.finish_reason, "stop_reason": completion.stop_reason,
            "truncated": completion.finish_reason == "length", "resolved_sampling": defaults,
        })
    return cells


def validate_batch(cells, stage, rows, seed, kind, campaign_id, scorer=None):
    require(len(cells) == len(rows), "Incomplete batch")
    for cell, row in zip(cells, rows, strict=True):
        fields = address(stage, row, seed, kind, campaign_id)
        fields.update(b0.response_for_checker(cell["raw_response"]))
        require(canonical({name: cell[name] for name in fields}) == canonical(fields),
                "Mixed revision, duplicate, reordered, timing or contaminated cell")
        defaults = cell["resolved_sampling"]
        spec = sampling(seed, row["max_new_tokens"])
        require(canonical({k: defaults[k] for k in spec}) == canonical(spec), "Wrong sampling settings")
        bits = cell["instruction_correct"]
        require(len(bits) == len(row["instruction_ids"]) > 0 and all(type(v) is bool for v in bits)
                and cell["correct"] is all(bits), "Inconsistent strict decision")
        ids = cell["response_token_ids"]
        require(0 < len(ids) == cell["response_tokens"] <= spec["max_tokens"]
                and all(type(i) is int and 0 <= i < 151936 for i in ids)
                and b0.EOS not in ids[:-1] and cell["stop_reason"] is None
                and ((cell["finish_reason"] == "length" and cell["truncated"] is True
                      and len(ids) == spec["max_tokens"])
                     or (cell["finish_reason"] == "stop" and cell["truncated"] is False
                         and ids[-1] == b0.EOS)), "Incomplete generation or wrong truncation")
        if scorer is not None:
            verdict = strict_decision(scorer, row, cell["response"])
            require(all(cell[k] == v for k, v in verdict.items()), "Strict replay disagrees")


def batches(requests, stages=STAGES, mode="both"):
    for stage in stages:
        for seed in passes(mode):
            for index in range(0, len(requests[stage]), b0.BATCH_SIZE):
                name = f"{stage}-{seed or 'greedy'}-{index:04d}.json"
                yield name, stage, seed, requests[stage][index:index + b0.BATCH_SIZE]


def sync_dir(root):
    if os.name == "posix":
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def commit_file(path, value):
    """One writer under the campaign lock. Interrupted pending writes are never read."""
    require(not path.exists(), f"Refusing to replace {path}")
    pending = path.parent / ".b0-pending"
    with pending.open("wb") as stream:
        stream.write(canonical(value).encode())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)
    sync_dir(path.parent)


def read_file(path):
    raw = path.read_bytes()
    value = json.loads(raw)
    require(raw == canonical(value).encode(), f"Noncanonical or duplicate JSON fields in {path}")
    return value


def open_campaign(work, protocol, requests, kind, *, create):
    expected = {**protocol, "kind": kind}
    names = {p.name for p in work.iterdir()} - {".b0.lock", ".b0-pending"}
    if not names and create:
        commit_file(work / "protocol.json", expected)
        names.add("protocol.json")
    allowed = {name for name, *_ in batches(requests)} | {"protocol.json", "runtime.json"}
    require("protocol.json" in names and names <= allowed, "Foreign, duplicate or timing files")
    require(canonical(read_file(work / "protocol.json")) == canonical(expected),
            "Mixed campaign, kind, revision, code or prompts")
    if "runtime.json" not in names:
        require(create and names == {"protocol.json"}, "Missing runtime provenance")
        return None
    runtime = read_file(work / "runtime.json")
    require(len(runtime["run_id"]) == 32 and
            runtime["backend"] == ("SYNTHETIC" if kind == "SYNTHETIC" else "V0"),
            "Mixed runtime kinds")
    return runtime


def load_batch(path, stage, rows, seed, kind, campaign_id, scorer=None):
    payload = read_file(path)
    cells = payload["cells"]
    require(fingerprint(cells) == payload["sha256"], f"Corrupted batch: {path.name}")
    validate_batch(cells, stage, rows, seed, kind, campaign_id, scorer)
    return cells


def run(work, root, bundle, stages, mode, *, synthetic=False):
    protocol, requests, scorer = bundle
    kind = "SYNTHETIC" if synthetic else "EXPERIMENT"
    require(synthetic or len(stages) == 1, "Only one live checkpoint per process")
    work.mkdir(parents=True, exist_ok=True)
    written = reused = 0
    timing = []
    with FileLock(str(work / ".b0.lock"), timeout=0):
        runtime = open_campaign(work, protocol, requests, kind, create=True)
        identity = {**protocol, "kind": kind}
        campaign_id = fingerprint([identity, runtime])
        pending = []
        for name, stage, seed, rows in batches(requests):
            selected = stage in stages and seed in passes(mode)
            if (work / name).exists():
                load_batch(work / name, stage, rows, seed, kind, campaign_id)
                if selected:
                    reused += len(rows)
            elif selected:
                pending.append((name, stage, seed, rows))
        engine = params = capacity = None
        if pending:
            if synthetic:
                observed = {"backend": "SYNTHETIC"}
            else:
                startup = Phase("cuda")
                engine, params, observed = start_stage(root, stages[0], requests[stages[0]])
                # Available blocks vary with free memory between launches. Preserve each
                # observation without treating the block count as a decoding parameter.
                capacity = observed.pop("kv_cache_token_capacity")
                timing.append(dict(phase="startup", stage=stages[0], kv_capacity=capacity, **startup.end()))
                print(canonical(timing[-1]), flush=True)
            if runtime is None:
                runtime = {**observed, "run_id": uuid4().hex}
                commit_file(work / "runtime.json", runtime)
                campaign_id = fingerprint([identity, runtime])
            require(canonical(runtime) == canonical({**observed, "run_id": runtime["run_id"]}),
                    "Engine settings changed")
        for name, stage, seed, rows in pending:
            if not synthetic:
                phase = Phase("cuda")
            cells = score_batch(stage, rows, seed, scorer, kind, campaign_id, engine, params)
            if not synthetic:
                timing.append(dict(phase="generate_and_score", batch=name, stage=stage, n=len(rows), seed=seed,
                                   **phase.end(sum(c["response_tokens"] for c in cells))))
                print(canonical(timing[-1]), flush=True)
            for cell in cells:
                cell["kv_cache_token_capacity"] = capacity
            validate_batch(cells, stage, rows, seed, kind, campaign_id)
            commit_file(work / name, {"cells": cells, "sha256": fingerprint(cells)})
            written += len(cells)
    return {"kind": kind, "written": written, "reused": reused, "campaign_id": campaign_id,
            "timing": timing}


def export(work, dest, bundle, kind, include_greedy, *, greedy_only=False):
    protocol, requests, scorer = bundle
    require(work.is_dir() and not dest.exists() and not dest.resolve().is_relative_to(work.resolve()),
            "Require an existing campaign and an unused export path outside it")
    require(not (greedy_only and include_greedy), "Choose one export mode")
    mode = "greedy" if greedy_only else "both" if include_greedy else "sample"
    dest.parent.mkdir(parents=True, exist_ok=True)
    counts = {"sample": 0, "greedy": 0}
    with FileLock(str(work / ".b0.lock"), timeout=0):
        runtime = open_campaign(work, protocol, requests, kind, create=False)
        identity = {**protocol, "kind": kind}
        campaign_id = fingerprint([identity, runtime])
        if greedy_only:
            require(not any((work / name).exists() for name, *_ in batches(requests, mode="sample")),
                    "Greedy-only evidence requires an isolated campaign")
        tmp = Path(tempfile.mkdtemp(prefix=f".{dest.name}-", dir=dest.parent))
        try:
            # Publish a complete directory in one rename. Never append to an earlier export.
            traces = tmp / "traces.jsonl"
            with traces.open("xb") as out:
                for name, stage, seed, rows in batches(requests, mode=mode):
                    path = work / name
                    require(path.is_file(), f"Missing batch: {name}")
                    cells = load_batch(path, stage, rows, seed, kind, campaign_id, scorer)
                    for cell in cells:
                        if kind == "EXPERIMENT":
                            require(cell["kv_cache_token_capacity"] >= b0.CONTEXT, "Missing KV capacity")
                        out.write((canonical(cell) + "\n").encode())
                        counts[cell["mode"]] += 1
                out.flush()
                os.fsync(out.fileno())
            require(counts == {"sample": 0 if greedy_only else 17312,
                               "greedy": 2164 if greedy_only or include_greedy else 0},
                    "Incorrect campaign coverage")
            commit_file(tmp / "prompts.json", requests)
            commit_file(tmp / "campaign.json", {
                **identity, "campaign_id": campaign_id, "runtime": runtime, "counts": counts,
                "traces": traces.name, "traces_sha256": b0.digest(traces),
                "prompts": "prompts.json", "prompts_sha256": b0.digest(tmp / "prompts.json"),
            })
            tmp.rename(dest)
            sync_dir(dest.parent)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
    return {"kind": kind, "counts": counts, "campaign": str(dest / "campaign.json")}


def plan(protocol):
    n = len(protocol["prompt_keys"]) * len(protocol["stages"])
    return {
        "kind": "DRY_RUN", "models_loaded": 0, "jobs_submitted": 0,
        "weights_verified": False, "seeds": list(SEEDS), "sample": n * len(SEEDS), "greedy": n,
        "keys_sha256": fingerprint(protocol["prompt_keys"]), "revision": b0.MODEL_REVISION,
        "stages": {stage: {k: info[k] for k in
                           ("folder", "template_sha256", "max_prompt_tokens", "requests_sha256")}
                   for stage, info in protocol["stages"].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--eval-assets", type=Path, default=DEFAULT_EVAL)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Fetch pinned scripts, prompts and small model files only")
    commands.add_parser("dry-run", help="Offline CPU check of all templates, inputs and scorer")
    mock = commands.add_parser("mock", help="CPU-only complete SYNTHETIC fixture")
    live = commands.add_parser("run", help="Live inference on one already-staged checkpoint")
    live.add_argument("--stage", choices=STAGES, required=True)
    live.add_argument("--mode", choices=("sample", "greedy", "both"), required=True)
    publish = commands.add_parser("export", help="Offline strict replay and atomic publication")
    publish.add_argument("--kind", choices=("SYNTHETIC", "EXPERIMENT"), required=True)
    publish.add_argument("--output-dir", type=Path, required=True)
    selection = publish.add_mutually_exclusive_group()
    selection.add_argument("--greedy-only", action="store_true")
    selection.add_argument("--include-greedy", action="store_true")
    for cmd in (mock, live, publish):
        cmd.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_metadata(args.assets_dir)
    bundle = load_assets(args.assets_dir, args.eval_assets)
    if args.command in ("dry-run", "prepare"):
        result = plan(bundle[0])
    elif args.command == "export":
        result = export(args.work_dir, args.output_dir, bundle, args.kind, args.include_greedy,
                        greedy_only=args.greedy_only)
    elif args.command == "mock":
        result = run(args.work_dir, args.assets_dir, bundle, STAGES, "both", synthetic=True)
    else:
        result = run(args.work_dir, args.assets_dir, bundle, (args.stage,), args.mode)
    print(canonical(result))


if __name__ == "__main__":
    main()
