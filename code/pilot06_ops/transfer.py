"""Transfer the input package only. No remote code can run from a partial copy."""

import hashlib
import json
import shlex
import subprocess
import time

BLOCK = 4 * 1024 * 1024
RECEIVE = """
import sys, os, hashlib, json
from pathlib import Path
block, size, whole, hashes, start = json.loads(sys.argv[1])
part = Path('private.tar.gz.part')
target = Path('private.tar.gz')
def sha(x): return hashlib.sha256(x).hexdigest()
if target.exists():
    if target.is_file() and not target.is_symlink() and sha(target.read_bytes()) == whole:
        print(whole)
        sys.exit(0)
    sys.exit(77)
if part.is_symlink(): sys.exit(77)
with part.open('a+b') as f:
    if os.name == 'posix':
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if f.tell() // block != start or f.tell() > size: sys.exit(77)
    f.seek(0)
    for idx, expected in enumerate(hashes):
        length = min(block, size - idx * block)
        if idx < start:
            if sha(f.read(length)) != expected: sys.exit(77)
            continue
        f.truncate(idx * block)
        chunk = sys.stdin.buffer.read(length)
        if len(chunk) < length: sys.exit(75)
        if sha(chunk) != expected: sys.exit(77)
        f.write(chunk)
        f.flush()
        os.fsync(f.fileno())
    f.seek(0)
    if sha(f.read()) != whole: sys.exit(77)
    os.link(part, target)
part.unlink()
print(whole)
"""


def manifest(data, start=0):
    sha = hashlib.sha256
    return [
        BLOCK,
        len(data),
        sha(data).hexdigest(),
        [sha(data[i : i + BLOCK]).hexdigest() for i in range(0, len(data), BLOCK)],
        start,
    ]


def send_bundle(pod, bundle, home):
    data = bundle.read_bytes()
    count = getattr(pod, "prior_interruptions", 0)
    cwd = "umask 077 && cd " + shlex.quote(home) + " && "
    started = time.monotonic()
    start = 0
    while count < 3:
        info = manifest(data, start)
        cmd = cwd + shlex.join(["python3", "-c", RECEIVE, json.dumps(info)])
        left = int(165 - (time.monotonic() - started))
        if left < 1:
            raise TimeoutError("input upload window expired")
        try:
            p = subprocess.run(
                [*pod.ssh, cmd],
                input=data[start * BLOCK :],
                capture_output=True,
                timeout=left,
            )
            code = p.returncode
            ok = code == 0 and p.stdout.strip() == info[2].encode()
        except subprocess.TimeoutExpired:
            code, ok = 124, False
        count += int(not ok)
        with (pod.local / "upload.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    dict(
                        offset=start * BLOCK,
                        blocks=len(info[3]),
                        sha256=info[2],
                        code=code,
                        verified=ok,
                        interruptions=count,
                    )
                )
                + "\n"
            )
        if ok:
            return
        if count >= 3 or code not in (75, 255, 124):
            break
        size = int(
            pod.command(
                cwd
                + "if test -f private.tar.gz.part; then stat -c %s private.tar.gz.part; else echo 0; fi",
                timeout=12,
            )
        )
        if not 0 <= size <= len(data):
            raise ValueError("invalid partial size")
        start = size // BLOCK
    raise RuntimeError("input checksum failed or interruption limit reached")
