"""A single SSH stream for the already verified A5000 calibration, no formal weights."""

import hashlib
import subprocess
import time
from . import TIMING, TIMING_SIZE
from .criteria import check
from pilot06_ops.bundle import digest, record
from pilot06_ops.transport import HOME, shell

BLOCK = 4 * 1024 * 1024
# The file name is fixed. Hash each received chunk and re-read the whole file
# before publishing it under the final name. No archive extraction via shell.
RECEIVE = """
import hashlib, os, sys, json
from pathlib import Path
size, expected, block = int(sys.argv[1]),sys.argv[2],int(sys.argv[3])
src=sys.stdin.buffer
part=Path("history.part")
with part.open("xb") as f:
    for i in range(0,size,block):
        want=src.read(32)
        n=min(size-i,block)
        buf=src.read(n)
        if len(buf)!=n or hashlib.sha256(buf).digest()!=want:sys.exit(73)
        f.write(buf)
    f.flush()
    os.fsync(f.fileno())
if src.read(1):sys.exit(76)
h=hashlib.sha256()
with part.open("rb") as f:
    for buf in iter(lambda:f.read(block),b""):
        h.update(buf)
if part.stat().st_size!=size or h.hexdigest()!=expected:sys.exit(77)
os.link(part,"history.tar.gz")
part.unlink()
print(expected)
"""


def frame(src, dst):
    h = hashlib.sha256()
    for buf in iter(lambda: src.read(BLOCK), b""):
        dst.write(hashlib.sha256(buf).digest())
        dst.write(buf)
        h.update(buf)
    return h.hexdigest()


def send_history(pod, timing, seconds):
    check(
        timing.stat().st_size == TIMING_SIZE and digest(timing) == TIMING,
        "timing digest mismatch",
    )
    # Use a file descriptor, not an unbounded communicate(input=...) buffer.
    # The receiver is a separate SSH command and never executes any checkpoint.
    framed = pod.local / "timing-framed.tmp"
    pod.renew(seconds)
    start = time.monotonic()
    with framed.open("xb") as dst:
        try:
            with timing.open("rb") as src:
                check(frame(src, dst) == TIMING, "timing archive changed")
        except Exception:
            dst.close()
            framed.unlink()
            raise
    try:
        cmd = f"umask 077 && cd {HOME} && " + shell(
            "python3", "-c", RECEIVE, TIMING_SIZE, TIMING, BLOCK
        )
        left = seconds - (time.monotonic() - start)
        check(left > 0, "transfer window exhausted")
        with framed.open("rb") as stream:
            result = subprocess.run(
                [*pod.ssh, cmd], stdin=stream, capture_output=True, timeout=left
            )
        check(
            result.returncode == 0 and result.stdout.strip() == TIMING.encode(),
            "timing transfer failed",
        )
        record(
            pod.local / "history-transfer.json",
            dict(
                bytes=TIMING_SIZE,
                sha256=TIMING,
                blocks=(TIMING_SIZE + BLOCK - 1) // BLOCK,
                elapsed_s=time.monotonic() - start,
                kind="TIMING",
            ),
        )
    finally:
        framed.unlink(missing_ok=True)
