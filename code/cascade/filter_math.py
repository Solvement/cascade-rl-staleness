"""Keep MATH prompts with exactly one, two, or three passes in four vLLM draws."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from .data import _write_rows, _write_text, prompt_id
from .eval_backend import VLLM, add_runtime_args, chat_tokens, positive_int
from .rewards import score_math

SAMPLES = 4
TEMPERATURE = 1.0
STATE_VERSION = 1


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _model_manifest(model):
    if not (model / "config.json").is_file():
        raise ValueError(f"Expected a local model directory at {model}")
    files = sorted(path for path in model.iterdir() if path.is_file())
    if not any(path.suffix in {".safetensors", ".bin"} for path in files):
        raise ValueError(f"No model weights at {model}")
    return {
        path.name: _digest(path)
        for path in files
        if path.suffix in {".safetensors", ".bin", ".json", ".jinja", ".model", ".tiktoken", ".txt"}
    }


def _read_input(path):
    payload = path.read_bytes()
    rows = [json.loads(line) for line in payload.decode("utf-8").split("\n") if line.strip()]
    if not rows or any(
        not isinstance(row, dict)
        or row.keys() != {"prompt", "target"}
        or any(not isinstance(value, str) or not value.strip() for value in row.values())
        for row in rows
    ):
        raise ValueError(f"{path} must contain nonempty prompt and target strings")
    ids = [prompt_id(row["prompt"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} contains duplicate normalized prompts")
    return rows, ids, hashlib.sha256(payload).hexdigest()


def _seed(base_seed, row_id):
    digest = hashlib.sha256(f"{base_seed}:{row_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFF_FFFF_FFFF_FFFF


def _initialize(db, identity, input_sha256, output):
    db.execute("BEGIN IMMEDIATE")
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS identity (value TEXT NOT NULL)")
        expected = json.dumps({**identity, "input_sha256": input_sha256}, sort_keys=True)
        previous = db.execute("SELECT value FROM identity").fetchone()
        if previous is None:
            if output.exists():
                raise ValueError(f"{output} already exists without matching filter state")
            db.execute("INSERT INTO identity VALUES (?)", (expected,))
        elif previous[0] != expected:
            raise ValueError("Filter state belongs to different input, model, or sampling settings")
        db.execute(
            "CREATE TABLE IF NOT EXISTS decisions "
            "(position INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, rewards TEXT NOT NULL, "
            "passes INTEGER NOT NULL, tokens INTEGER NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS batches "
            "(start INTEGER PRIMARY KEY, prompts INTEGER NOT NULL, tokens INTEGER NOT NULL, "
            "generate_seconds REAL NOT NULL, batch_seconds REAL NOT NULL)"
        )
        db.execute("CREATE TABLE IF NOT EXISTS responses "
                   "(position INTEGER PRIMARY KEY, completions TEXT NOT NULL)")
        if db.execute("SELECT COUNT(*) FROM responses").fetchone() != db.execute(
                "SELECT COUNT(*) FROM decisions").fetchone():
            raise ValueError("Missing original responses for committed filter rows")


def _grade_batch(engine, batch, ids, *, max_new_tokens, seed):
    inputs = [chat_tokens(engine.tokenizer, row["prompt"]) for row in batch]
    started = perf_counter()
    generated = engine.generate(
        inputs, max_tokens=max_new_tokens, temperature=TEMPERATURE, n=SAMPLES,
        seeds=[_seed(seed, row_id) for row_id in ids],
    )
    generate_seconds = perf_counter() - started
    decisions = []
    for row, request in zip(batch, generated, strict=True):
        samples = sorted(request.outputs, key=lambda out: out.index)
        if [out.index for out in samples] != list(range(SAMPLES)):
            raise ValueError(f"Expected sample indices 0 through {SAMPLES - 1}")
        rewards = [score_math(out.text, row["target"]) for out in samples]
        if any(reward not in (0.0, 1.0) for reward in rewards):
            raise ValueError("Math filter expects binary rewards")
        decisions.append((json.dumps(rewards), int(sum(rewards)), sum(len(out.token_ids) for out in samples)))
    return decisions, generate_seconds, [
        json.dumps([out.text for out in sorted(req.outputs, key=lambda out: out.index)], ensure_ascii=False)
        for req in generated
    ]


def _publish(db, output, rows, ids, identity, input_sha256, requested):
    decisions = []
    counts = Counter()
    for position, row_id, rewards, passes, tokens in db.execute("SELECT * FROM decisions ORDER BY position"):
        if position != len(decisions) or row_id != ids[position]:
            raise ValueError("Filter state does not align with the input row order")
        keep = 1 <= passes <= 3
        counts[passes] += 1
        decisions.append({
            "id": row_id, "input_line": position + 1, "passes": passes, "keep": keep,
            "rewards": json.loads(rewards), "completion_tokens": tokens,
        })
    batch_totals = db.execute(
        "SELECT SUM(prompts), SUM(tokens), SUM(generate_seconds), SUM(batch_seconds) FROM batches"
    ).fetchone()
    profiled_prompts, tokens, generate_seconds, batch_seconds = (value or 0 for value in batch_totals)
    if profiled_prompts != len(decisions):
        raise ValueError("Filter state contains incomplete profiling records")

    _write_rows(output, (rows[entry["input_line"] - 1] for entry in decisions if entry["keep"]))
    _write_rows(output.with_suffix(".decisions.jsonl"), decisions)
    def audit():
        for index, (position, texts) in enumerate(db.execute("SELECT * FROM responses ORDER BY position")):
            if index != position:
                raise ValueError("Wrong response position")
            for sample, (text, reward) in enumerate(zip(
                    json.loads(texts), decisions[index]["rewards"], strict=True)):
                yield dict(group_id=index, prompt_id=ids[index], sample=sample, **rows[index],
                           completion=text, reward=reward, seed=_seed(identity["seed"], ids[index]))
    evidence = output.with_suffix(".responses.jsonl")
    _write_rows(evidence, audit())
    summary = {
        "responses_sha256": _digest(evidence),
        "input_sha256": input_sha256,
        "output_sha256": _digest(output),
        "settings": identity,
        "input_rows": len(rows),
        "requested_rows": requested,
        "processed_rows": len(decisions),
        "full_input_processed": len(decisions) == len(rows),
        "kept_rows": sum(counts[k] for k in range(1, SAMPLES)),
        "pass_counts": {k: counts[k] for k in range(SAMPLES + 1)},
        "profile": {
            "completion_tokens": tokens,
            "generate_seconds": generate_seconds,
            "batch_seconds": batch_seconds,
            "generation_tokens_per_second": tokens / generate_seconds if generate_seconds else None,
            "pipeline_prompts_per_second": len(decisions) / batch_seconds if batch_seconds else None,
        },
    }
    _write_text(output.with_suffix(".summary.json"), (json.dumps(summary, indent=2) + "\n",))
    return summary


def filter_rows(data, output, identity, make_engine, *, limit, batch_size):
    """Resume from committed batches and publish their selected training rows."""
    state = output.with_suffix(".state.sqlite3")
    paths = [data, output, state, output.with_suffix(".summary.json"), output.with_suffix(".decisions.jsonl")]
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Input, output, and filter sidecars must have distinct paths")
    rows, ids, input_sha256 = _read_input(data)
    requested = len(rows) if limit is None else min(limit, len(rows))
    output.parent.mkdir(parents=True, exist_ok=True)
    engine = None
    with closing(sqlite3.connect(state)) as db:
        _initialize(db, identity, input_sha256, output)
        while True:
            db.execute("BEGIN IMMEDIATE")
            with db:
                start = db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
                if start > requested:
                    raise ValueError("Requested limit is below the number of previously processed rows")
                if start == requested:
                    return _publish(db, output, rows, ids, identity, input_sha256, requested)
                stop = min(start + batch_size, requested)
                if engine is None:
                    engine = make_engine()
                started = perf_counter()
                decisions, generate_seconds, responses = _grade_batch(
                    engine, rows[start:stop], ids[start:stop],
                    max_new_tokens=identity["max_new_tokens"], seed=identity["seed"],
                )
                tokens = sum(row[2] for row in decisions)
                db.executemany(
                    "INSERT INTO decisions VALUES (?, ?, ?, ?, ?)",
                    ((i, ids[i], *decision) for i, decision in enumerate(decisions, start)),
                )
                db.executemany("INSERT INTO responses VALUES (?, ?)", enumerate(responses, start))
                db.execute(
                    "INSERT INTO batches VALUES (?, ?, ?, ?, ?)",
                    (start, stop - start, tokens, generate_seconds, perf_counter() - started),
                )
            print(json.dumps({"processed": stop, "requested": requested, "batch_tokens": tokens,
                              "generation_seconds": generate_seconds}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local Qwen3-1.7B model directory")
    parser.add_argument("--data", required=True, type=Path, help="Unfiltered math training JSONL")
    parser.add_argument("--output", required=True, type=Path, help="Filtered math training JSONL")
    parser.add_argument("--limit", type=positive_int, help="Cumulative input prefix to process for a pilot")
    parser.add_argument("--max-new-tokens", type=positive_int, default=2048)
    parser.add_argument("--max-model-len", type=positive_int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    add_runtime_args(parser)
    args = parser.parse_args()
    if args.max_model_len <= args.max_new_tokens:
        parser.error("--max-model-len must leave room for prompt tokens")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0, 1]")

    model = args.model.resolve()
    identity = {
        "state_version": STATE_VERSION,
        "model": str(model),
        "model_files_sha256": _model_manifest(model),
        "vllm_version": version("vllm"),
        "math_verify_version": version("math-verify"),
        "reward_source_sha256": _digest(Path(__file__).with_name("rewards.py")),
        "samples": SAMPLES,
        "temperature": TEMPERATURE,
        "top_p": 1.0,
        "top_k": -1,
        "repetition_penalty": 1.0,
        "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len,
        "enable_thinking": False,
        "seed": args.seed,
    }
    from .provenance import QWEN, require_pinned_source
    require_pinned_source(model, identity["model_files_sha256"])
    identity["model_revision"] = QWEN["revision"]

    def make_engine():
        return VLLM(model, None, max_model_len=args.max_model_len,
                    gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed)

    summary = filter_rows(
        args.data, args.output, identity, make_engine, limit=args.limit, batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
