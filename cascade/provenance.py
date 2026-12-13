"""Content IDs for the frozen policy, PEFT checkpoints, and response banks."""
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from time import time_ns

QWEN = json.loads(Path(__file__).with_name("qwen3.json").read_text(encoding="utf-8"))


def require_pinned_source(path, fingerprint):
    if (path is None or path.resolve().name != QWEN["revision"] or fingerprint != QWEN["sha256"]):
        raise ValueError("Expected the pinned Qwen3-1.7B snapshot and matching weight and tokenizer hashes")


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_fingerprint(path):
    if path is None:
        return None
    if (path / "adapter_config.json").exists() or not (path / "config.json").is_file():
        raise ValueError("--model requires a standalone merged checkpoint directory")
    weights = sorted(path.glob("*.safetensors")) or sorted(path.glob("pytorch_model*.bin"))
    if not weights:
        raise ValueError("--model is missing its standalone model weights")
    names = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "vocab.json", "added_tokens.json", "merges.txt",
             "chat_template.jinja", "model.safetensors.index.json", "pytorch_model.bin.index.json"}
    metadata = [path / name for name in sorted(names) if (path / name).is_file()]
    return {file.name: file_sha256(file) for file in metadata + weights}


def content_id(fingerprint):
    if fingerprint is None:
        return None
    payload = json.dumps(fingerprint, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def adapter_id(path):
    if path is None:
        return None
    weights = path / "adapter_model.safetensors"
    if not weights.is_file():
        weights = path / "adapter_model.bin"
    return content_id({file.name: file_sha256(file) for file in [weights, path / "adapter_config.json"]})


def checkpoint_record(checkpoint, step, spec):
    return {
        **{k: spec[k] for k in ("attempt_id", "cell_id") if k in spec},
        "step": step, "adapter": str(checkpoint.resolve()), "model_id": spec.get("model_id"),
        "adapter_id": adapter_id(checkpoint),
    }


@contextmanager
def execution(output, spec, steps, resume):
    """Persist the actual process outcome, even when the last logged update was successful."""
    record = {
        **{k: spec[k] for k in ("attempt_id", "cell_id") if k in spec},
        "schema": "cascade-execution-v2.1", "adapter_root": str(output.resolve()),
        "job_id": os.environ.get("SLURM_JOB_ID"), "started_ns": time_ns(), "steps": steps,
        "resume": str(resume.resolve()) if resume else None,
        **{name: spec[name] for name in ("stage", "k", "seed", "model_id", "data_sha256")},
    }

    def save(status):
        row = json.dumps({**record, "status": status}, sort_keys=True) + "\n"
        temporary = output / "execution.json.tmp"
        temporary.write_text(row, encoding="utf-8")
        temporary.replace(output / "execution.json")
        with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(row)

    # A preemption or hard kill leaves an explicit incomplete record.
    save("incomplete")
    try:
        yield
    except BaseException as error:
        record.update(ended_ns=time_ns(), error_type=type(error).__name__)
        save("nonfinite" if isinstance(error, FloatingPointError) else "crashed")
        raise
    else:
        record["ended_ns"] = time_ns()
        save("complete")


def require_stage1(model, expected, adapter=None, step=None, fingerprint=None):
    """P7. Bind every consumer to an independently frozen, reloaded model ID."""
    if not model or not expected:
        raise ValueError("Require the merged --model and frozen --stage1-id")
    manifest = model / "merge.json"
    if not manifest.is_file():
        raise ValueError("Stage 1 requires the reload report from cascade.merge")
    report = json.loads(manifest.read_text(encoding="utf-8"))
    actual = content_id(fingerprint if fingerprint is not None else model_fingerprint(model))
    if not (report.get("source_id") == content_id(QWEN["sha256"]) and
            actual == expected == report.get("model_id") and actual != report["source_id"]):
        raise ValueError("Unexpected merged stage-1 content ID or source")
    from cascade.s1_source import verify_source
    verify_source(report, model)
    import math
    for key in ("premerge_to_reload_max_abs", "premerge_to_reload_mean_abs",
                "merged_to_reload_max_abs", "repeat_max_abs"):
        value = report.get(key)
        if (not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or
                (key in ("merged_to_reload_max_abs", "repeat_max_abs") and value > 0.001)):
            raise ValueError("Missing or invalid merge drift evidence")
    if step is not None and ((step == 0) != (adapter is None) or step < 0):
        raise ValueError("Step zero must score the merged model and later steps require adapters")
    if adapter is not None:
        checkpoint = json.loads((adapter / "checkpoint.json").read_text(encoding="utf-8"))
        if (checkpoint.get("model_id") != expected or checkpoint.get("adapter_id") != adapter_id(adapter)
                or (step is not None and checkpoint.get("step") != step)):
            raise ValueError("Stage-2 checkpoint or step differs from the frozen reference")
    return actual
