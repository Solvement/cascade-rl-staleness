"""Immutable inputs for the full B0 campaign. Metadata preparation never fetches weights."""

import json
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from cascade import b0
from cascade.eval_assets import instruction_rows
from cascade.evaluate import strict_scorer

PINS = json.loads(Path(__file__).with_name("b0_pins.json").read_text(encoding="utf-8"))
STAGES = ("SFT", "RLHF", "IFRL", "MathRL")
SEEDS = tuple(range(1101, 1109))
SFT_SUFFIX = "<think>\n\n</think>\n\n"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    return sha256(canonical(value).encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def model_dir(root, stage):
    return root / "models" / b0.MODEL_REVISION / PINS["stages"][stage]["folder"]


def prepare_metadata(root):
    """Download only the fixed small-file allowlist. The checker comes from E0 eval assets."""
    local = {}

    def fetch(repo, revision, destination, files):
        for name, expected in files.items():
            path = destination / name
            if not path.exists():
                if expected in local:
                    data = local[expected].read_bytes()
                else:
                    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
                    with urlopen(url, timeout=60) as stream:
                        data = stream.read(16 * 1024 * 1024)
                require(sha256(data).hexdigest() == expected, f"Download mismatch: {name}")
                path.parent.mkdir(exist_ok=True, parents=True)
                with NamedTemporaryFile(dir=destination, delete=False) as tmp:
                    tmp.write(data)
                Path(tmp.name).replace(path)
            require(b0.digest(path) == expected, f"Pinned asset mismatch: {name}")
            local[expected] = path

    fetch(b0.UPSTREAM_REPO, b0.UPSTREAM_REVISION, root / "upstream", b0.UPSTREAM_SHA256)
    for stage in STAGES:
        info = PINS["stages"][stage]
        require(all(name.endswith((".txt", ".json")) for name in info["files"]), "Unexpected asset")
        fetch(b0.MODEL_REPO, b0.MODEL_REVISION, model_dir(root, stage).parent,
              {f"{info['folder']}/{name}": digest for name, digest in info["files"].items()})


def check_weights(path, shards):
    """Verify actual bytes against Hub LFS OIDs, including the two-shard SFT layout."""
    for name, spec in shards.items():
        file = path / name
        require(file.is_file() and file.stat().st_size == spec["bytes"]
                and b0.digest(file) == spec["sha256"], f"Missing or mismatched shard: {file}")


def verify_folder(path, stage):
    info = PINS["stages"][stage]
    extras = {p.name for p in path.iterdir()} - info["files"].keys() - info["shards"].keys()
    require(not extras, f"Unpinned files in {stage}: {sorted(extras)}")
    for name, digest in info["files"].items():
        require(b0.digest(path / name) == digest, f"{stage} metadata mismatch: {name}")
    index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    require(set(index["weight_map"].values()) == info["shards"].keys(), f"{stage} shard index")


def requests_for(stage, tokenizer, path, rows):
    model = json.loads((path / "config.json").read_text(encoding="utf-8"))
    generation = json.loads((path / "generation_config.json").read_text(encoding="utf-8"))
    special = tokenizer.convert_tokens_to_ids(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
    require(special == [b0.PAD, b0.IM_START, b0.EOS] and tokenizer.pad_token_id == b0.PAD
            and tokenizer.eos_token_id == model["eos_token_id"] == b0.EOS
            and model["max_position_embeddings"] == b0.CONTEXT
            and model["architectures"] == ["Qwen3ForCausalLM"]
            and generation["eos_token_id"] == (b0.PAD if stage == "SFT" else b0.EOS),
            f"{stage} native tokens, generation defaults or architecture changed")
    requests = []
    for row in rows:
        prompt = row["prompt"]
        messages = [{"role": "user", "content": prompt}]
        template = dict(add_generation_prompt=True, enable_thinking=False)
        if stage == "SFT":
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, **template)
            expected = f"<|im_start|>user\n{prompt}<|im_end|>\n{b0.ASSISTANT_PREFIX}{SFT_SUFFIX}"
            require(rendered == expected, "Unexpected non-thinking SFT template")
        else:
            rendered = b0.render_prompt(tokenizer, prompt)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        require(ids == tokenizer.apply_chat_template(messages, tokenize=True, **template)
                and 0 < len(ids) < b0.CONTEXT, f"{stage} tokenization failed for {row['key']}")
        requests.append({**row, "rendered_prompt": rendered, "prompt_token_ids": ids,
                         "max_new_tokens": b0.CONTEXT - len(ids)})
    return requests


def checker(eval_root, rows):
    for name, expected in PINS["checker"].items():
        require(b0.digest(eval_root / name) == expected, f"Strict checker input changed: {name}")
    google = eval_root / "scorers/instruction_following_eval/data/input_data.jsonl"
    require(list(instruction_rows(google)) == rows, "Google and NVIDIA IFEval prompts differ")
    scorer = strict_scorer(eval_root, "ifeval")
    for name in PINS["checker"]:
        if name.endswith(".py"):
            module = name.removeprefix("scorers/").removesuffix(".py").replace("/", ".")
            require(Path(sys.modules[module].__file__).resolve() == (eval_root / name).resolve(),
                    f"Wrong strict checker import: {module}")
    return scorer


def load_assets(root, eval_root):
    from transformers import AutoTokenizer

    require(PINS["repo"] == b0.MODEL_REPO and PINS["revision"] == b0.MODEL_REVISION
            and PINS["ifeval_revision"] == b0.IFEVAL_REVISION
            and set(STAGES) == PINS["stages"].keys() and SEEDS == b0.SAMPLE_SEEDS,
            "B0 protocol or pinned revision mismatch")
    rows = b0.checked_rows(root)
    keys = [row["key"] for row in rows]
    require(all(type(key) is int for key in keys), "Invalid IFEval keys")
    scorer = checker(eval_root.resolve(), rows)
    stages, requests = {}, {}
    for stage in STAGES:
        info = PINS["stages"][stage]
        path = model_dir(root, stage)
        require(path.name == f"Nemotron-Cascade-8B-{stage}", "Wrong stage folder")
        verify_folder(path, stage)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        batch = requests[stage] = requests_for(stage, tokenizer, path, rows)
        require(fingerprint(batch) == info["requests_sha256"], f"Drift in {stage} tokenized inputs")
        stages[stage] = {
            **info, "repo": b0.MODEL_REPO, "revision": b0.MODEL_REVISION,
            "tokenizer_sha256": b0.tokenizer_hashes(path),
            "template_sha256": sha256(tokenizer.chat_template.encode()).hexdigest(),
            "max_prompt_tokens": max(len(row["prompt_token_ids"]) for row in batch),
            "generation_config": json.loads((path / "generation_config.json").read_text(encoding="utf-8")),
        }
        del tokenizer
    protocol = {
        "schema": "cascade-b0-1", "metric": "ifeval_prompt_strict", "timing_only": False,
        "producer": "cascade.b0_production", "protocol": "approximate-non-thinking-v1",
        "source_sha256": {name: b0.digest(Path(__file__).with_name(name)) for name in
                          ("b0_production.py", "b0.py", "b0_assets.py", "eval_timing.py", "eval_assets.py", "evaluate.py")},
        "prompt_keys": keys, "stages": stages, "sample_seeds": list(SEEDS),
        "context": b0.CONTEXT, "batch_size": b0.BATCH_SIZE, "native_eos_token_id": b0.EOS,
        "enable_thinking": False, "add_generation_prompt": True, "langdetect_seed": 0,
        "upstream": {"repo": b0.UPSTREAM_REPO, "revision": b0.UPSTREAM_REVISION,
                     "sha256": b0.UPSTREAM_SHA256},
        "ifeval_revision": b0.IFEVAL_REVISION, "checker_sha256": PINS["checker"],
        "versions": {pkg: version(pkg) for pkg in
                     ("transformers", "tokenizers", "jinja2", "nltk", "langdetect")},
    }
    return protocol, requests, scorer
