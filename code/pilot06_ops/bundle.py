"""Build one private Linux transfer package from explicit project inputs. No Git or cache trees."""

from hashlib import sha256
from pathlib import Path
import gzip
import io
import json
import tarfile

from .budget import PILOT

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def roster(pool, analysis):
    from pilot06.inputs import PANEL, POOL, SPLITS, validate, panel
    from cascade.math_pool import verify

    data, assets = (ROOT / "artifacts/raw" / p for p in ("e0-v2-data", "eval"))
    validate(data, SPLITS)
    validate(pool, POOL)
    verify(pool / "math_filtered.jsonl", batch=8, steps=144, revision="e352")
    panel(assets)
    validate(assets, PANEL)
    files = {}
    for parent, names, prefix in [
        (data, SPLITS, "inputs/data"),
        (pool, POOL, "inputs/pool"),
        (assets, (*PANEL, "manifest.json"), "inputs/eval"),
    ]:
        for name in names:
            files[f"{prefix}/{name}"] = parent / name
    for pattern in ("nltk_data/**/*", "scorers/**/*-LICENSE"):
        for path in assets.glob(pattern):
            if path.is_file() and "__pycache__" not in path.parts:
                files["inputs/eval/" + path.relative_to(assets).as_posix()] = path
    for pattern in (
        "cascade/**/*.py",
        "cascade/*.json",
        "pilot06/*.py",
        "pilot06/*.sh",
        "pilot06/*.txt",
        "pilot06/*.json",
        "pilot06_ops/*.py",
        "hpc/data.sha256",
        "hpc/__init__.py",
        "hpc/resume_probe.py",
        "hpc/summarize.py",
        "requirements-*.txt",
        "cascade/ifevalg/LICENSE",
    ):
        for path in ROOT.glob(pattern):
            if path.is_file() and not path.name.startswith("test_"):
                files["app/" + path.relative_to(ROOT).as_posix()] = path
    for name in ("pilot06_analysis",):
        for path in (analysis / name).glob("*.py"):
            if not path.name.startswith("test_") and path.name != "synthetic.py":
                files[f"app/{name}/{path.name}"] = path
    for name in (
        "pilot06/__main__.py",
        "pilot06_analysis/__main__.py",
        "pilot06_ops/__main__.py",
        "pilot06/install.sh",
        "cascade/ifevalg/LICENSE",
        "requirements-core.txt",
        "requirements-data.txt",
        "requirements-eval.txt",
    ):
        if "app/" + name not in files:
            raise ValueError(f"missing program {name}")
    if any(p.is_symlink() or not p.is_file() for p in files.values()):
        raise ValueError("missing or indirect pilot input")
    return files


def pack(pool, analysis, output):
    files = roster(pool, analysis)
    inventory = {}
    with (
        output.open("xb") as raw,
        gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=3
        ) as zipped,
        tarfile.open(fileobj=zipped, mode="w") as tf,
    ):
        for name, path in sorted(files.items()):
            payload = path.read_bytes()
            if name.endswith(".sh"):
                payload = payload.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mode = 0o700 if name.endswith(".sh") else 0o600
            tf.addfile(info, io.BytesIO(payload))
            inventory[name] = sha256(payload).hexdigest()
        checks = "".join(f"{h}  {name}\n" for name, h in inventory.items()).encode()
        info = tarfile.TarInfo("SHA256SUMS")
        info.size = len(checks)
        info.mode = 0o600
        tf.addfile(info, io.BytesIO(checks))
    return dict(pilot=PILOT, files=len(files), sha256=digest(output), private=True)


def record(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(
            value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2
        )
        stream.write("\n")
