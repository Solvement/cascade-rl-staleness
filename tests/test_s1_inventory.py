from pathlib import Path

import pytest

from hpc.s1_inventory import check_attempts, verify_manifest
from cascade.provenance import file_sha256


def test_attempt_rows_preserve_requeues_and_failures(s1_run):
    old = (Path(__file__).resolve().parents[1]/"docs"/"g0"/"76343-terminal.psv").read_bytes()
    new = (s1_run(restarts=3).parent/"s1-terminal.sacct").read_bytes()
    run = "SYNTHETIC-S1"
    current = "987654321"
    lines = []
    for line in (old+new).decode().splitlines():
        jid, db, *rest = line.split("|")
        title = run if jid == current else "other"
        lines.append("|".join((jid, db, title, *rest, "10")))

    def audit(data):
        check_attempts("\n".join(data).encode(), old, new, current, run)

    audit(lines[::-1])
    for damaged in (lines[1:], lines[:-1], lines+[lines[0]], [s.replace(run, "changed") for s in lines],
                    [s.replace("|FAILED|", "|COMPLETED|") for s in lines]):
        with pytest.raises(ValueError):
            audit(damaged)


def test_checkpoint_manifest_complete(tmp_path):
    folder = tmp_path/"checkpoint-8"
    folder.mkdir()
    path = folder/"sample"
    path.write_bytes(b"sample")
    manifest = tmp_path/"hashes"
    manifest.write_text(f"{file_sha256(path)}  {path}\n")
    assert verify_manifest(folder, manifest) == file_sha256(manifest)
    (folder/"extra").write_text("untracked")
    with pytest.raises(ValueError, match="manifest"):
        verify_manifest(folder, manifest)
