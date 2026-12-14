"""Reuse the reviewed app and 8192 KL implementation, omit the history importer."""

import tarfile
import io
import hashlib
from pathlib import Path
from pilot06_ops.bundle import digest
from pilot06_fresh.criteria import check
from . import ORIGINAL_PACKAGE


def pack(source, out):
    check(digest(source) == ORIGINAL_PACKAGE, "unknown e533e package")
    with tarfile.open(source, "r:gz") as tf:
        files = {
            x.name: tf.extractfile(x).read()
            for x in tf
            if x.isfile() and x.name != "SHA256SUMS"
        }
    check(len(files) == 262, "wrong roster")
    files["app/pilot06_tier/original.json"] = files.pop(
        "app/pilot06_fresh/original.json"
    )
    del files["app/pilot06_fresh/stage.py"]
    for name in ("__init__.py", "stage.py", "bound.py"):
        data = Path(__file__).with_name(name).read_bytes()
        compile(data, name, "exec")
        member = (
            "app/pilot06_bound/__init__.py"
            if name == "bound.py"
            else "app/pilot06_tier/" + name
        )
        files[member] = data
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(b).hexdigest()}  {k}\n" for k, b in sorted(files.items())
    ).encode()
    with tarfile.open(out, "x:gz", compresslevel=3) as dst:
        for name, b in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(b)
            info.mode = 0o700 if name.endswith(".sh") else 0o600
            dst.addfile(info, io.BytesIO(b))
    return dict(
        original=ORIGINAL_PACKAGE,
        files=len(files) - 1,
        bytes=out.stat().st_size,
        sha256=digest(out),
    )
