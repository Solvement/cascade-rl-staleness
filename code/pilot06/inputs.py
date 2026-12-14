"""Private input import and immutable, local-only checks for pilot-0.6B."""
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import sys

from cascade import continuity as c, ifeval_protocol, math_pool
from cascade.eval_contract import FROZEN
from cascade.pilot_evidence import roster
from cascade.provenance import file_sha256, model_fingerprint

PILOT = "pilot-0.6B"
E456 = "b26d74877a48553f7c7d5f1e91a23e14cfac3d633f1e38218e4f29720375f497"
REPO = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
BASE = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
BASE_ID = c.identity(BASE)
ROOT = Path(__file__).resolve().parents[1]
SPLITS = {Path(name).name: sha for line in (ROOT/"hpc/data.sha256").read_text().splitlines()
          for sha, name in [line.split()]}
POOL = {"math_filtered.jsonl": math_pool.descriptor()["pool_sha256"],
        "math_filtered.decisions.jsonl": math_pool.descriptor()["filter_sha256"],
        "math_filtered.summary.json": math_pool.SUMMARY}
PANEL = {**FROZEN["scorers"], **{k+".jsonl": v["sha256"] for k, v in FROZEN["benchmarks"].items()}}
VERSIONS = {"torch": "2.6.0", "transformers": "4.52.4", "trl": "0.18.1", "vllm": "0.8.5",
            "peft": "0.15.2", "accelerate": "1.7.0", "math-verify": "0.9.0",
            "datasets": "3.6.0", "numpy": "1.26.4", "xformers": "0.0.29.post2"}
EXPERIMENT = dict(pilot=PILOT, kind="EXPERIMENT", synthetic=False)
TIMING = dict(pilot=PILOT, kind="TIMING", synthetic=False)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def files(root):
    result = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "Indirect input or output")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = file_sha256(path)
    return result


def code_id():
    paths = [*ROOT.glob("pilot06/*.py"), *ROOT.glob("cascade/**/*.py"),
             *ROOT.glob("cascade/*.json"), ROOT/"hpc/resume_probe.py",
             ROOT/"hpc/summarize.py", ROOT/"hpc/data.sha256", ROOT/"pilot06/install.sh",
             *ROOT.glob("requirements-*.txt")]
    return c.identity({p.relative_to(ROOT).as_posix(): file_sha256(p) for p in paths
                       if not p.name.startswith("test_")})


def validate(src, expected):
    errors = [name for name, sha in expected.items()
              if not (src/name).is_file() or file_sha256(src/name) != sha]
    require(not errors, "Missing or wrong input: "+", ".join(errors))


def import_files(src, dest, expected):
    validate(src, expected)
    for name, sha in expected.items():
        output = dest/name
        if not output.exists():
            output.parent.mkdir(parents=True, exist_ok=True)
            with (src/name).open("rb") as source, output.open("xb") as target:
                shutil.copyfileobj(source, target)
        require(not output.is_symlink() and file_sha256(output) == sha, "Conflicting "+name)


def panel(assets):
    roster(assets)
    m = c.read(assets/"manifest.json")
    require(m["source_revisions"] == FROZEN["source_revisions"] and
            m["benchmarks"] == {k: p["sha256"] for k, p in FROZEN["benchmarks"].items()},
            "Evaluation source mismatch")
    return ifeval_protocol.protocol(assets)


def prepare(root, a):
    data, assets = root/"data", root/"assets"
    if a.data_dir:
        import_files(a.data_dir, data, SPLITS)
    elif not data.exists():
        raise ValueError("Supply the frozen six files with --data-dir")
    if a.pool_dir:
        import_files(a.pool_dir, data, POOL)
    elif a.data_dir and (a.data_dir/"math_filtered.jsonl").exists():
        import_files(a.data_dir, data, POOL)
    if a.assets_dir:
        src = a.assets_dir
        import_files(src, assets, {**PANEL, "manifest.json": file_sha256(src/"manifest.json")})
        for name in ("nltk_data", "scorers"):
            origins = {k: v for k, v in files(src/name).items()
                       if "__pycache__" not in k and (name == "nltk_data" or k.endswith("-LICENSE"))}
            import_files(src/name, assets/name, origins)
    elif not assets.exists():
        from cascade.eval_assets import prepare as prepare_assets
        prepare_assets(assets, None)
    validate(data, SPLITS)
    validate(data, POOL)
    require(ifeval_protocol.identity(panel(assets)) == E456, "Expected e456 on CPython 3.11.18")
    if a.model_dir:
        import_files(a.model_dir, root/"base", BASE)
    elif not (root/"base").exists():
        from huggingface_hub import snapshot_download
        src = snapshot_download(REPO, revision=REV, allow_patterns=list(BASE),
                                token=False, cache_dir=root/".cache")
        import_files(Path(src), root/"base", BASE)
    info = verify_inputs(root)
    if not (root/"inputs.json").exists():
        c.publish(root/"inputs.json", info)
    require(info == c.read(root/"inputs.json"), "Use the original prepared environment")
    return info


def check_pool(data):
    from cascade.data import prompt_id
    from cascade.eval_assets import read_jsonl
    key = math_pool.verify(data/"math_filtered.jsonl", batch=8, steps=144, revision="e352")
    info = c.read(data/"math_filtered.summary.json")
    kept = iter(read_jsonl(data/"math_filtered.jsonl"))
    seen = set()
    counts = [0]*5
    for i, (row, dec) in enumerate(zip(read_jsonl(data/"math_train.jsonl"),
                                       read_jsonl(data/"math_filtered.decisions.jsonl"), strict=True), 1):
        pid = prompt_id(row["prompt"])
        require(pid not in seen and dec["id"] == pid and dec["input_line"] == i,
                "Duplicate or mismatched source")
        seen.add(pid)
        draws = dec["rewards"]
        require(len(draws) == 4 and all(v in (0, 1) for v in draws), "Bad decision")
        n = int(sum(draws))
        counts[n] += 1
        keep = 1 <= n <= 3
        require(dec["passes"] == n and dec["keep"] is keep and (not keep or next(kept, None) == row),
                "Changed eligibility or source order")
    require(next(kept, None) is None and info["full_input_processed"] is True
            and len(seen) == info["input_rows"] == info["requested_rows"] == info["processed_rows"] == 6947
            and sum(counts[1:4]) == info["kept_rows"] == 1922 and info["settings"]["samples"] == 4
            and info["input_sha256"] == math_pool.TRAIN and info["output_sha256"] == key["pool_sha256"]
            and counts == [info["pass_counts"][str(n)] for n in range(5)], "Unverified pool totals")
    return key


def verify_inputs(root):
    validate(root/"data", {**SPLITS, **POOL})
    pool = check_pool(root/"data")
    require(model_fingerprint(root/"base") == BASE and files(root/"base") == BASE, "Pilot base mismatch")
    assets = root/"assets"
    score = panel(assets)
    require(ifeval_protocol.identity(score) == E456, "Wrong IFEval scoring environment")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(root/"base", local_files_only=True)
    prompt = tokenizer.apply_chat_template([dict(role="user", content="1")], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    require(prompt.endswith("<think>\n\n</think>\n\n") and tokenizer.eos_token_id == 151645
            and tokenizer.pad_token_id == 151643, "Native template or tokenizer mismatch")
    return dict(pilot=PILOT, repo=REPO, revision=REV, base_model_id=BASE_ID,
                base=BASE, splits=SPLITS, math_pool=pool, pool=POOL, panel_id=c.identity(FROZEN),
                nltk_id=c.identity(files(assets/"nltk_data")), ifeval_protocol=score,
                ifeval_protocol_id=ifeval_protocol.identity(score), code_id=code_id())


def runtime():
    require(sys.implementation.name == "cpython" and sys.version_info[:3] == (3, 11, 18)
            and sys.platform == "linux" and platform.machine() == "x86_64", "Linux CPython 3.11 x86_64 required")
    versions = {name: version(name) for name in VERSIONS}
    require(all(versions[k].split("+")[0] == v for k, v in VERSIONS.items()), "Wrong training environment")
    return dict(python=platform.python_version(), versions=versions)


# CUDA reports usable bytes. ECC and device reservations reduce nominal capacity.
GPU_GIB = {
    "NVIDIA RTX A5000": (22, 24),
    "NVIDIA GeForce RTX 3090": (22, 24),
    "NVIDIA A40": (42, 48),
    "NVIDIA L40S": (42, 48),
    "NVIDIA A100-SXM4-80GB": (75, 80),
    "NVIDIA A100 80GB PCIe": (75, 80),
    "NVIDIA A100-PCIE-80GB": (75, 80),
}


def gpu():
    import torch
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported() and
            torch.version.cuda == "12.4", "One visible CUDA 12.4 BF16 GPU required")
    name = torch.cuda.get_device_name()
    size = torch.cuda.get_device_properties(0).total_memory
    require(name in GPU_GIB and all("MIG-" not in os.getenv(key, "").upper()
                                    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")),
            "Unsupported or partitioned GPU")
    low, high = GPU_GIB[name]
    require(type(size) is int and low*2**30 <= size <= high*2**30, "Unexpected GPU capacity")
    return dict(name=name, bytes=size, cuda=torch.version.cuda)


def offline(root):
    for key in ("RESUME", "SLURM_RESTART_COUNT", "RANK", "LOCAL_RANK"):
        require(os.environ.get(key, "0") == "0", "No resume, scheduler restart or distributed execution")
    require(os.environ.get("WORLD_SIZE", "1") == "1", "One process only")
    # Initialize the single-device Accelerator before vLLM sets rank.
    os.environ.pop("LOCAL_RANK", None)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      VLLM_USE_V1="0", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
                      TOKENIZERS_PARALLELISM="false", NLTK_DATA=str(root/"assets/nltk_data"))
