"""Assemble a private fresh-run bundle. Never modify the original app or recovery package."""

import hashlib
import io
import tarfile
from pathlib import Path
from pilot06_ops.bundle import digest
from pilot06_recovery import PINS
from pilot06_recovery.pack import ORIGINAL
from .criteria import check

APP532 = "8121e9079d0a4fc61b01bfb73023c25eb69c53a0971962c330fd9d0b8adb7612"


def bank_files(app532):
    """Reuse the reviewed generation, scoring and locked dispatch with new source pins only."""
    check(digest(app532) == APP532, "unknown e532 sources")
    with tarfile.open(app532, "r:gz") as tf:

        def code(name):
            return (
                tf.extractfile("app/pilot06_recovery/" + name + ".py").read().decode()
            )

        phase = code("phase")
        reference = code("reference")
        cli = code("__main__")
    reference = reference.replace(
        "FAILED, PARTIAL, PROTOCOL, SOURCE, WEIGHTS", "PROTOCOL, SOURCE, binding"
    )
    # Keep all sampling and KL code byte-for-byte, including preflight over both domains.
    reference = (
        reference[: reference.index("def receipt():")]
        + "def receipt():\n    return dict(binding, code_sha256=module_hashes())\n\n\n"
        + reference[reference.index("def build_bank(") :]
    )
    cli = (
        cli[: cli.index("from . import FAILED,")]
        + "from . import PROTOCOL, SOURCE\n\n\n"
        + cli[
            cli.index("def run_process(") : cli.index(
                '        if args[2:] == ["attest"]'
            )
        ]
        + cli[cli.index("        a = parse(args)") :]
    )
    cli = cli.replace("pilot06_recovery.phase", "pilot06_bound.phase")
    check(
        "def quarantine" not in cli
        and "pilot06_bound.phase" in cli
        and "PARTIAL" not in reference,
        "unexpected bank source",
    )
    return {
        "__init__.py": Path(__file__).with_name("bound.py").read_bytes(),
        "__main__.py": cli.encode(),
        "reference.py": reference.encode(),
        "phase.py": phase.encode(),
    }


def pack(bundle, app532, protocol, output):
    check(
        digest(bundle) == ORIGINAL and digest(protocol) == PINS["protocol.json"],
        "old inputs changed",
    )
    with tarfile.open(bundle, "r:gz") as src:
        files = {
            m.name: src.extractfile(m).read()
            for m in src
            if m.isfile() and m.name.startswith(("app/", "inputs/"))
        }
    check(len(files) == 254, "wrong original file count")
    for name in ("__init__.py", "stage.py", "criteria.py"):
        files["app/pilot06_fresh/" + name] = Path(__file__).with_name(name).read_bytes()
    files["app/pilot06_fresh/original.json"] = protocol.read_bytes()
    for name, content in bank_files(app532).items():
        compile(content, name, "exec")
        files["app/pilot06_bound/" + name] = content
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {key}\n"
        for key, data in sorted(files.items())
    ).encode()
    with tarfile.open(output, "x:gz", compresslevel=3) as dst:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mode = 0o700 if name.endswith(".sh") else 0o600
            dst.addfile(item, io.BytesIO(data))
    return dict(
        files=len(files) - 1,
        original=ORIGINAL,
        bank_sources=APP532,
        bytes=output.stat().st_size,
        sha256=digest(output),
    )
