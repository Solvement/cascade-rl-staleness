"""Versioned, externally pinned full snapshots of the independent attempt ledger."""
import os
from pathlib import Path
import shutil

from cascade.continuity import ROOT, check, identity, publish, read, table

ARCHIVE = Path("evidence/registers")


def extend(before, after):
    """Sorted cell IDs are not chronological. Extend each cell and write-once file set."""
    latest = {(x["cell_id"], x["ordinal"]): x for x in after["attempts"]}
    for old in before["attempts"]:
        row = latest.get((old["cell_id"], old["ordinal"]))
        check(row is not None and row["attempt_id"] == old["attempt_id"]
              and old["files"].items() <= row["files"].items()
              and ("terminal.json" not in old["files"] or row == old), "register not an extension")


def chain(archive, head):
    entries = []
    for folder in archive.iterdir() if archive.exists() else ():
        check(folder.is_dir() and not folder.is_symlink(), "bad snapshot directory")
        entry = read(folder/"snapshot.json")
        check(type(entry["sequence"]) is int and entry["register_id"] == folder.name, "misfiled snapshot")
        entries.append(entry)
    previous, seen, before = None, {}, None
    for seq, entry in enumerate(sorted(entries, key=lambda x: x["sequence"]), 1):
        key = entry["register_id"]
        check(key not in seen
              and entry == dict(sequence=seq, register_id=key, previous_snapshot_id=previous)
              and len(key) == 64 and all(c in "0123456789abcdef" for c in key),
              "snapshot order")
        folder = archive/key
        listing = read(folder/"register.json")
        check(not folder.is_symlink() and not (folder/"external").is_symlink()
              and identity(listing) == key and table(folder/"external") == listing, "snapshot bytes")
        if before is not None:
            extend(before, listing)
            check(listing != before, "snapshot replay")
        before = listing
        previous = identity(entry)
        seen[key] = previous
    check(previous == head, "external snapshot head mismatch")
    return seen, before


def capture(head, root=ROOT, archive=ARCHIVE):
    """Call at a stable observation boundary. Publish once and seal the new head independently."""
    seen, before = chain(archive, head)
    listing = table(root)
    check(listing["count"] > 0, "empty register")
    if before is not None:
        extend(before, listing)
    key = identity(listing)
    if key in seen:
        check(seen[key] == head, "rollback")
        return key, head
    dest = archive/key
    check(not dest.resolve().is_relative_to(root.resolve()), "snapshot within register")
    dest.mkdir(parents=True)
    shutil.copytree(root, dest/"external", symlinks=True)
    check(table(dest/"external") == listing == table(root), "concurrent change, no snapshot published")
    publish(dest/"register.json", listing)
    seq = len(seen)+1
    new = publish(dest/"snapshot.json", dict(sequence=seq, register_id=key, previous_snapshot_id=head))
    chain(archive, new)
    return key, new


def resolve(key, head, root=ROOT, archive=ARCHIVE):
    seen, last = chain(archive, head)
    check(key in seen, "unknown register")
    check(last == table(root), "unsealed or truncated live register")
    return archive/key/"external", seen[key]


def active():
    return resolve(os.environ["CASCADE_REGISTER_ID"], os.environ["CASCADE_SNAPSHOT_HEAD"])
