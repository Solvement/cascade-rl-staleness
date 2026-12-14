"""Verify public files against SHA256SUMS, independent of Git or the network."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    seen = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if (name in seen or path.is_symlink() or not path.resolve().is_relative_to(ROOT)
                or not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest):
            raise SystemExit(f"Invalid or changed file: {name}")
        seen.add(name)
    if not seen:
        raise SystemExit("Empty manifest")
    print(f"Verified {len(seen)} files")


if __name__ == "__main__":
    main()
