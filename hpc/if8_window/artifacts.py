"""Read-only external fingerprint checks. No path discovery, cache population or inference."""
import hashlib
import json
import os
import re
from pathlib import Path

from .package import verify_tree
from .policy import require


def file_digest(path, expected):
    require(re.fullmatch("[0-9a-f]{64}", expected) and path.is_file(), "Missing pin or file")
    before = path.stat()
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
        after = os.fstat(f.fileno())
    require(os.path.samestat(before, after) and os.path.samestat(after, path.stat()) and
            (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
            and before.st_size > 0 and actual == expected, "External artifact changed")
    return actual


def snapshot(hub, spec):
    rev = spec["revision"]
    require(spec["repo"] == "Qwen/Qwen3-1.7B" and re.fullmatch("[0-9a-f]{40}", rev),
            "Unexpected snapshot")
    base = hub / "models--Qwen--Qwen3-1.7B"
    root = base / "snapshots" / rev
    require(not root.is_symlink() and root.resolve().is_relative_to(hub.resolve()), "Snapshot alias")
    names = set(spec["sha256"])
    require({"config.json", "tokenizer.json", "model.safetensors.index.json"} <= names
            and any(p.endswith(".safetensors") for p in names), "Incomplete snapshot specification")
    observed = {p.name for p in root.iterdir() if p.name.endswith((".safetensors", ".bin"))
                or p.name in names}
    require(observed == names, "Missing or extra weights")
    result = {}
    for name in sorted(names):
        require(Path(name).name == name and name not in (".",".."), "Invalid snapshot member")
        dest = (root / name).resolve(strict=True)
        require(dest.parent in (root.resolve(), (base/"blobs").resolve())
                and dest.is_relative_to(base.resolve()), "Foreign snapshot member")
        result[name] = file_digest(dest, spec["sha256"][name])
    return result


def inspect(code, report, scratch, image, overlay, trusted):
    """Paths must be supplied explicitly. Image/overlay hashes require an independent baseline."""
    verify_tree(code, report)
    code, scratch, image, overlay = map(Path, (code, scratch, image, overlay))
    require(not image.is_symlink() and not overlay.is_symlink() and image != overlay,
            "Invalid image or overlay")
    pins = {"sif": file_digest(image, trusted["sif"]), "overlay": file_digest(overlay, trusted["overlay"])}
    for line in (code/"hpc/data.sha256").read_text().splitlines():
        checksum, name = line.split()
        p = scratch/name
        require(name.startswith("data/") and p.resolve().is_relative_to((scratch/"data").resolve())
                and not p.is_symlink() and name not in pins, "Dataset path")
        pins[name] = file_digest(p, checksum)
    require("data/if_train.jsonl" in pins, "Missing training split")
    pins["model"] = snapshot(scratch/".cache/huggingface/hub",
                             json.loads((code/"cascade/qwen3.json").read_bytes()))
    return pins


if __name__ == "__main__":
    raise SystemExit("DENIED: external paths unavailable")
