"""Reproducible local review archive. No state, secrets, weights or scheduler commands."""
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

FROZEN = "62fefceaa0fa3c596e0d933905588454702fd6fd"
LEDGER = "5f2807abc7a3eb119c099a3f0ed961b23b9d5abc"
SEED_FIX = "43cb9a2ad44ddf16aad2c5eb8fe2082527934913"
TRAIN_BLOB = "0d2c9da33781044fcef8f977504a50d1f9c16ea6"
FILES = """hpc/if8_batch.py hpc/container.sh hpc/qwen.sh hpc/probe_cuda.py hpc/summarize.py hpc/data.sha256 hpc/burst-py311.lock cascade/qwen3.json cascade/train.py cascade/train_ops.py cascade/provenance.py cascade/rewards.py cascade/if_adapter.py
cascade/ifevalg/LICENSE cascade/ifevalg/instructions.py cascade/ifevalg/instructions_registry.py
cascade/ifevalg/instructions_util.py requirements-core.txt requirements-data.txt""".split()
CURRENT = ["hpc/if8_window/" + f + ".py" for f in
           ("__init__", "__main__", "policy", "guard", "watch", "payload", "package")]
CURRENT += ["docs/g0/window-gpu.psv", "docs/g0/window-account.txt"]
LEGACY = "02ab9b4295f2ae0d0fff2eb1816355c09ee5f1df"
LEGACY_REPORT = "87f2e8b7403b477202b50d4aa2e09b8e4160a0e3"
ORIGINAL = CURRENT.copy()
CURRENT += ["hpc/if8_window/" + p + ".py" for p in ("telemetry", "journal", "replay")]
CURRENT += ["tests/test_if8_batch.py", "tests/test_if8_window.py",
            "tests/test_if8_evidence.py", "tests/if8_fake_process.py"]
V2 = "311dd1e1df6aeece0021e9712ab8c8839f0b9a64"
V2_REPORT = "79f8d1803db8d386b4027d72ef02e1a12e69173a"
SECOND = CURRENT.copy()
CURRENT += ["hpc/if8_window/" + p + ".py" for p in ("accounting", "artifacts", "collector", "runtime")]
CURRENT += ["tests/test_if8_interfaces.py", "tests/if8_group.pl"]
V3 = "8d23297ddb6651f2f77fa191ab3550d8712474c2"
V3_REPORT = "57e59908938c55f4f53baed618209bc6b8bb993b"
NATIVE = "58272bf66b197e4294d75fa975e564405dc3e58f"
NATIVE_REPORT = "45f868a0fc90daf54e9fbf43682269962a4138e3"
OLD_IO = (NATIVE, "dad3bf95a17cebfa98f89b0d023d515daa2a248f")
THIRD = CURRENT.copy()
CURRENT += ["hpc/if8_window/" + p + ".py" for p in ("native", "inventory", "bridge", "worker")]
CURRENT += ["tests/test_if8_native.py"]
ROOT = Path(__file__).resolve().parents[2]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT, timeout=10)


def inputs(ref):
    rev = git("rev-parse", "--verify", ref + "^{commit}").decode().strip()
    if rev == LEGACY_REPORT:
        rev = LEGACY  # the original report pins its source revision, not its own commit
    if rev == V2_REPORT:
        rev = V2
    if rev == V3_REPORT:
        rev = V3
    if rev == NATIVE_REPORT:
        rev = NATIVE
    for base in (FROZEN, SEED_FIX):
        if git("rev-parse", base + ":cascade/train.py").decode().strip() != TRAIN_BLOB:
            raise ValueError("Training blob changed")
    result = {p: git("cat-file", "blob", f"{FROZEN}:{p}") for p in FILES}
    result["docs/plan/e0-attempts.csv"] = git("cat-file", "blob", LEDGER + ":docs/plan/e0-attempts.csv")
    for p in {LEGACY: ORIGINAL, V2: SECOND, V3: THIRD}.get(rev, CURRENT):
        result[p] = git("cat-file", "blob", rev + ":" + p)
    # Keep the measured configuration, sample/trace code and checks exactly. Replace
    # the old unsupervised driver, and downgrade its acceptance write to a draft.
    name = "hpc/if8_batch.py"
    src = result[name]
    prefix, separator, _ = src.partition(b"\ndef main():")
    if not separator or prefix.count(b'publish(out / "if8.json"') != 1:
        raise ValueError("Unexpected audited batch structure")
    draft = b"draft.json" if rev in (LEGACY, V2) else b"staged-draft.json"
    if rev in OLD_IO:
        # Reproduce the retired 45f868a archive only. New packages keep
        # 62fefce provenance and both original byte-level checks.
        old = b'model = Path(subprocess.check_output(["bash", "hpc/qwen.sh"], text=True).strip())'
        check = b' and file_sha256(DATA) == DATA_SHA'
        if prefix.count(old) != 1 or prefix.count(check) != 1:
            raise ValueError("Unknown preflight")
        prefix = prefix.replace(check, b"").replace(
            old, b"from hpc.if8_window.inventory import preflight_data\n    model = preflight_data(DATA, DATA_SHA)")
        lib = "cascade/provenance.py"
        left, sep, rest = result[lib].partition(b"def model_fingerprint(path):")
        _, end, right = rest.partition(b"def content_id(")
        if not sep or not end:
            raise ValueError("Unknown fingerprint helper")
        result[lib] = left + b"from hpc.if8_window.inventory import model_fingerprint\n\n\n" + end + right
    result[name] = prefix.replace(b'publish(out / "if8.json"', b'publish(out / "' + draft + b'"') + (
        b'\nif __name__ == "__main__":\n    raise SystemExit("DENIED: offline review")\n')
    return result, rev, sha(src)


def assemble(ref):
    files, rev, original_batch = inputs(ref)
    manifest = dict(scope="offline-only", schema={LEGACY:1, V2:2, V3:3}.get(rev, "native-source"),
                    frozen=FROZEN, guard=rev, ledger=LEDGER,
                    original_batch_sha256=original_batch, train_blob=TRAIN_BLOB, seed_fix=SEED_FIX,
                    files={k: sha(v) for k, v in sorted(files.items())})
    files["MANIFEST.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.mode, info.size, info.mtime = 0o644, len(data), 0
            archive.addfile(info, io.BytesIO(data))
    content = buf.getvalue()
    return content, dict(manifest, tar_sha256=sha(content), manifest_sha256=sha(files["MANIFEST.json"]))


def verify_tree(directory, report):
    # Use a fresh immutable code directory separate from logs, models and data.
    directory = Path(directory)
    external = (directory / "MANIFEST.json").read_bytes()
    if sha(external) != report["manifest_sha256"]:
        raise ValueError("Different manifest")
    expected = json.loads(external)["files"]
    if expected != report["files"]:
        raise ValueError("Unexpected manifest members")
    names = set()
    for p in directory.rglob("*"):
        if p.is_symlink():
            raise ValueError("Symlink in code tree")
        if p.is_file():
            names.add(p.relative_to(directory).as_posix())
    if names != set(expected) | {"MANIFEST.json"}:
        raise ValueError("Unexpected code files")
    for key, val in expected.items():
        if sha((directory / key).read_bytes()) != val:
            raise ValueError("Modified file " + key)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    archive, report = assemble(args.ref)
    with args.output.open("xb") as f:
        f.write(archive)
    print(json.dumps(report, indent=2, sort_keys=True))
