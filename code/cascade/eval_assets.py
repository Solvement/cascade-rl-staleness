"""Prepare pinned benchmark inputs and official scorers on a networked CPU host."""

import json
import random
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

BENCHMARKS = ("ifeval", "ifbench", "math500", "gsm8k", "mmlu_redux")
DEFAULT_ASSETS = Path("artifacts/raw/eval")
DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
IFEVAL_REVISION = "4f8b1d34ffe4f6440b4ed5a14af16b22699e8546"
IFBENCH_REVISION = "36e538d6c7fd293a810c662db36f2e359f87855d"
HF_SOURCES = {
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"),
    "mmlu_redux": ("edinburgh-dawg/mmlu-redux", "3720db6aeb3d019de48bf37916c1a54074ff4997"),
}
NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}
MMLU_SEED = 20261211
MMLU_PER_SUBJECT = 10
CHOICES = "ABCD"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def append_jsonl(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def download_files(repo, revision, files, destination):
    for source, local_name in files.items():
        path = destination / local_name
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(f"https://raw.githubusercontent.com/{repo}/{revision}/{source}",
                     timeout=60) as response:
            path.write_bytes(response.read())


def instruction_rows(path):
    for row in read_jsonl(path):
        yield {
            "id": str(row["key"]),
            "key": row["key"],
            "prompt": row["prompt"],
            "instruction_ids": row["instruction_id_list"],
            "kwargs": row["kwargs"],
        }


def math_rows(path):
    for index, row in enumerate(read_jsonl(path)):
        yield {
            "id": str(row.get("unique_id", index)),
            "prompt": row["problem"] + "\n\nShow your work and put your final answer in \\boxed{...}.",
            "target": row["answer"],
        }


def gsm_rows(path):
    from pyarrow.parquet import read_table

    for index, row in enumerate(read_table(path).to_pylist()):
        yield {
            "id": str(index),
            "prompt": row["question"] + "\n\nEnd with a line in the format #### <number>.",
            "target": row["answer"].rsplit("####", 1)[1].strip(),
        }


def mmlu_rows(directory):
    from datasets import Dataset

    rng = random.Random(MMLU_SEED)
    files = sorted(directory.glob("*/*.arrow"))
    if len(files) != 30:
        raise ValueError(f"Expected 30 MMLU-Redux subjects, found {len(files)}")
    for path in files:
        subject = path.parent.name
        candidates = [(index, row) for index, row in enumerate(Dataset.from_file(str(path)))
                      if row["error_type"] == "ok"]
        for index, row in sorted(rng.sample(candidates, MMLU_PER_SUBJECT)):
            choices = row["choices"]
            if len(choices) != len(CHOICES):
                raise ValueError(f"Expected four MMLU choices for {subject}:{index}")
            options = "\n".join(f"{label}. {choice}" for label, choice in zip(CHOICES, choices))
            yield {
                "id": f"{subject}:{index}",
                "subject": subject,
                "prompt": f"{row['question']}\n\n{options}\n\nAnswer with only A, B, C, or D.",
                "target": CHOICES[int(row["answer"])],
            }


def prepare(assets, model, revision=None, *, tokenizer_only=False):
    import nltk
    from huggingface_hub import hf_hub_download, snapshot_download

    assets.mkdir(parents=True, exist_ok=True)
    manifest_path = assets / "manifest.json"
    manifest_path.unlink(missing_ok=True)
    vendor = assets / "scorers"
    ifeval_files = ("evaluation_lib.py", "instructions.py", "instructions_util.py",
                    "instructions_registry.py", "data/input_data.jsonl")
    download_files(
        "google-research/google-research", IFEVAL_REVISION,
        {**{f"instruction_following_eval/{name}": f"instruction_following_eval/{name}"
            for name in ifeval_files},
         "LICENSE": "IFEval-LICENSE"}, vendor,
    )
    ifbench_files = ("__init__.py", "classic_instructions.py", "instructions.py",
                     "instructions_util.py", "instructions_registry.py", "data/IFBench_test.jsonl")
    download_files(
        "allenai/IFBench", IFBENCH_REVISION,
        {**{f"ifbench/{name}": f"ifbench/{name}" for name in ifbench_files},
         "evaluation_lib.py": "ifbench_evaluation_lib.py", "LICENSE": "IFBench-LICENSE"}, vendor,
    )
    nltk_dir = assets / "nltk_data"
    for name in NLTK_RESOURCES:
        nltk.download(name, download_dir=str(nltk_dir), quiet=True, raise_on_error=True)

    def hub_file(benchmark, name):
        repo, commit = HF_SOURCES[benchmark]
        return Path(hf_hub_download(repo, name, revision=commit, repo_type="dataset",
                                    cache_dir=assets / "hub-cache"))

    mmlu_repo, mmlu_revision = HF_SOURCES["mmlu_redux"]
    mmlu_snapshot = Path(snapshot_download(mmlu_repo, revision=mmlu_revision, repo_type="dataset",
                                           allow_patterns="*/*.arrow",
                                           cache_dir=assets / "hub-cache"))
    sources = {
        "ifeval": instruction_rows(vendor / "instruction_following_eval/data/input_data.jsonl"),
        "ifbench": instruction_rows(vendor / "ifbench/data/IFBench_test.jsonl"),
        "math500": math_rows(hub_file("math500", "test.jsonl")),
        "gsm8k": gsm_rows(hub_file("gsm8k", "main/test-00000-of-00001.parquet")),
        "mmlu_redux": mmlu_rows(mmlu_snapshot),
    }
    manifest = {
        "benchmarks": {},
        "source_revisions": {
            "ifeval": ["google-research/google-research", IFEVAL_REVISION],
            "ifbench": ["allenai/IFBench", IFBENCH_REVISION],
            **HF_SOURCES,
        },
        "model": None,
    }
    for name, rows in sources.items():
        path = assets / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                append_jsonl(stream, row)
        manifest["benchmarks"][name] = sha256(path.read_bytes()).hexdigest()

    if model:
        if revision is None and model == DEFAULT_MODEL:
            revision = MODEL_REVISION
        else:
            from huggingface_hub import HfApi

            revision = HfApi().model_info(model, revision=revision).sha
        patterns = ["*.json", "*.jinja", "*.model", "*.txt", "*.py", "*.tiktoken"]
        if not tokenizer_only:
            patterns.append("*.safetensors")
        model_path = f"models/{revision}"
        snapshot_download(model, revision=revision, local_dir=assets / model_path,
                          allow_patterns=patterns)
        if not tokenizer_only and not any((assets / model_path).glob("*.safetensors")):
            raise ValueError(f"{model}@{revision} did not provide any safetensors weights")
        manifest["model"] = {"repo": model, "revision": revision, "path": model_path,
                             "tokenizer_only": tokenizer_only}
    write_json(manifest_path, manifest)
    return manifest
