"""Package only pre-attested application sources and the separate e532 module."""

import hashlib
import io
import tarfile
from pathlib import Path
from pilot06_ops.bundle import digest
from pilot06_ops.verify import check

ORIGINAL = "5e2b627f919118fd27d9eca1bfa414973441a796849b9aef0c692a0a404d7a2e"


def pack(old, output):
    check(digest(old) == ORIGINAL, "not the original bundle")
    extra = {
        p.name: p.read_bytes()
        for p in Path(__file__).parent.glob("*.py")
        if not p.name.startswith("test_")
    }
    check(
        set(extra)
        == {
            "__init__.py",
            "__main__.py",
            "phase.py",
            "reference.py",
            "controller.py",
            "pack.py",
        },
        "unreviewed recovery files",
    )
    with tarfile.open(old, "r:gz") as src:
        files = {
            m.name: src.extractfile(m).read()
            for m in src
            if m.isfile() and m.name.startswith("app/")
        }
    check(
        "app/pilot06/install.sh" in files and "app/pilot06/scoring.py" in files,
        "original code absent",
    )
    files.update({"app/pilot06_recovery/" + k: v for k, v in extra.items()})
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    files["SHA256SUMS"] = "".join(
        f"{v}  {k}\n" for k, v in sorted(hashes.items())
    ).encode()
    with tarfile.open(output, "x:gz", compresslevel=3) as dst:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mode = 0o700 if name.endswith(".sh") else 0o600
            dst.addfile(item, io.BytesIO(data))
    return dict(
        files=len(hashes),
        code_only=True,
        original=ORIGINAL,
        sha256=digest(output),
        bytes=output.stat().st_size,
    )
