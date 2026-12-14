"""Evidence for complete earlier pairs suppressed by a later failed arm."""

from hashlib import sha256
import gzip
from pathlib import PurePosixPath
import re
import tarfile

from pilot06_analysis.common import canonical, file_hash, hashed, identity, parse, read
from pilot06_analysis.effects import effects
from pilot06_analysis.panels import panel

from .transitions import require


class _HashingReader:
    """Only the single forward stream supplied to gzip can update the digest."""

    def __init__(self, source):
        self.source = source
        self.hash = sha256()

    def read(self, size=-1):
        data = self.source.read(size)
        self.hash.update(data)
        return data


def stream_hashes(archive, anchor):
    """Check the compressed bytes consumed, including footer and any suffix."""
    require(archive and hashed(anchor), "missing independent archive pin")
    with archive.open("rb") as f:
        source = _HashingReader(f)
        with gzip.GzipFile(fileobj=source, mode="rb") as raw:
            with tarfile.open(fileobj=raw, mode="r|") as stream:
                hashes = _members(stream)
                # tar iteration stops at the first zero block. Consume through gzip
                # EOF as well, to check CRC and cover read-ahead and trailing bytes.
                while block := stream.fileobj.read(1 << 20):
                    require(not block.strip(b"\0"), "unexpected data after tar members")
        require(
            not source.read(1) and source.hash.hexdigest() == anchor,
            "archive byte digest mismatch",
        )
    return hashes


def _members(stream):
    hashes = {}
    for member in stream:
        name = member.name
        path = PurePosixPath(name)
        require(
            member.isfile()
            and name not in hashes
            and path.parts
            and name == path.as_posix()
            and all(
                re.fullmatch("[a-zA-Z0-9_.-]+", s) and not s.endswith(".")
                for s in path.parts
            ),
            "bad archive member",
        )
        h = sha256()
        size = 0
        with stream.extractfile(member) as f:
            for data in iter(lambda: f.read(1 << 20), b""):
                size += len(data)
                h.update(data)
        require(size == member.size, "short archive member")
        hashes[name] = h.hexdigest()
    return hashes


def reconstruct(root, primary, seeds):
    """Use the unchanged scorer inputs and primary effect function on the checked prefix."""
    plan = read(root / "protocol.json")
    gate = primary["gate"]

    def read_panel(name, stage, k, seed, step):
        ident = identity(
            plan,
            stage,
            k,
            seed,
            gate["model_id"],
            gate["s1_source_id"],
            primary["runs"][name]["attempt_id"],
        )
        result = panel(root / "eval" / name / f"{step:03d}", plan, ident, step)
        require(
            result.trace == primary["runs"][name]["evaluations"][-1]["traces_sha256"],
            "changed prior endpoint",
        )
        return result

    s1 = read_panel("S1", "S1", 1, 100, 0)
    ends = {
        (k, seed): read_panel(f"I1-k{k}-s{seed}", "I1", k, seed, 144)
        for seed in seeds
        for k in (4, 1)
    }
    return effects(s1, ends, seeds)


def _prefix(primary):
    require(
        primary["status"] == "diagnostic"
        and primary["gate"]["passed"]
        and "partial_effects" not in primary
        and primary["mode"] == "study",
        "not a suppressed completed prefix",
    )
    names = []
    for name in primary["execution_order"]:
        if not primary["runs"][name]["complete"]:
            break
        names.append(name)
    names = names[: len(names) // 2 * 2]
    seeds = primary["seeds"][: len(names) // 2]
    remaining_cells = primary["execution_order"][len(names) :]
    require(seeds and remaining_cells, "no verified leading pairs")
    return names, seeds, remaining_cells


def prior_report(primary, seeds, remaining_cells, table):
    """Recreate the state before the first subsequent arm was registered."""
    old_runs = {
        name: run
        if name not in remaining_cells
        else dict(evaluations=[], step0="S1/000", complete=False)
        for name, run in primary["runs"].items()
    }
    return dict(
        primary,
        runs=old_runs,
        completed_pairs=seeds,
        partial_effects=table,
        issues=[
            dict(component=x, reason="not started in this export")
            for x in remaining_cells
        ],
    )


def recover(root, primary, previous, archive, anchor):
    """Use independently pinned stream bytes, never a list signed by the run."""
    if previous is archive is anchor is None:
        return None
    names, seeds, remaining_cells = _prefix(primary)
    hashes = stream_hashes(archive, anchor)

    def checked_metadata(name):
        data = (root / name).read_bytes()
        require(hashes.get(name) == sha256(data).hexdigest(), "different prior export")
        return parse(data)

    for name in ("protocol.json", "evidence/freeze.json"):
        checked_metadata(name)
    if not primary["synthetic"]:
        checked_metadata("evidence/e535-source.json")
        checked_metadata("inputs.json")
    folders = ["bank", "merged"]
    for name in ("base", "S1", *names):
        if name != "base":
            folders.append("runs/" + name)
        for point in primary["runs"][name]["evaluations"]:
            folders.append(f"eval/{name}/{point['step']:03d}")
    for folder in folders:
        path = folder + "/terminal.json"
        term = checked_metadata(path)
        require(
            term["status"] == "complete"
            and type(term["returncode"]) is int
            and term["returncode"] == 0,
            "incomplete prior terminal",
        )
        if folder.startswith("runs/") and not primary["synthetic"]:
            steps = 96 if folder == "runs/S1" else 144
            checkpoint_dirs = {f"checkpoint-{step}" for step in range(8, steps + 1, 8)}
            actual = {
                name.split("/")[0]
                for name in term["files"]
                if name.startswith("checkpoint-")
            }
            require(
                actual == checkpoint_dirs
                and all(
                    f"{directory}/{fn}" in term["files"]
                    for directory in checkpoint_dirs
                    for fn in (
                        "checkpoint.json",
                        "adapter_config.json",
                        "adapter_model.safetensors",
                        "optimizer.pt",
                        "trainer_state.json",
                        "rng_state.pth",
                        "scheduler.pt",
                        "cascade_rollout.pt",
                    )
                ),
                "unverified training payload",
            )
        for prefix, files in (
            (folder, term["files"]),
            ("evidence/" + folder, term.get("evidence", {})),
        ):
            if not primary["synthetic"]:
                actual = {
                    name[len(prefix) + 1 :]: h
                    for name, h in hashes.items()
                    if name.startswith(prefix + "/") and name != path
                }
                require(files and actual == files, "full stream inventory mismatch")
            for relative, digest in files.items():
                require(
                    hashed(digest) and hashes.get(prefix + "/" + relative) == digest,
                    "missing or different prior payload",
                )
    # In a real export this includes model.safetensors. A fixture has a symbolic model.
    model = checked_metadata("merged/merge.json")["model_sha256"]
    require(
        primary["synthetic"] or "model.safetensors" in model, "missing merged weights"
    )
    for name, digest in model.items():
        require(hashes.get("merged/" + name) == digest, "missing earlier merged model")
    table = reconstruct(root, primary, seeds)
    if previous is not None:
        before = read(previous)
        for run in before["runs"].values():
            run.pop("cost_usd", None)
        old = prior_report(primary, seeds, remaining_cells, table)
        require(canonical(before) == canonical(old), "prior main table mismatch")
    return table


def validate_light_copy(directory, hashes):
    """Bind the earlier received directory to the exact earlier light snapshot."""
    observed = {}
    for p in directory.rglob("*"):
        require(
            not p.is_symlink() and p.resolve().is_relative_to(directory.resolve()),
            "indirect prior file",
        )
        if p.is_file():
            name = p.relative_to(directory).as_posix()
            require(
                p.suffix in (".json", ".jsonl", ".csv", ".log", ".txt")
                and p.name not in ("tokenizer.json", "vocab.json", "merges.txt")
                and name in hashes,
                "not the pinned light export",
            )
            observed[name] = file_hash(p)
    require(observed == hashes, "incomplete or changed prior light export")


def light_table(root, primary, earlier, hashes):
    """A clean earlier paired table, never verification of weight bytes."""
    _, seeds, _ = _prefix(primary)
    done = earlier.get("completed_pairs", [])
    require(
        done and done == seeds[: len(done)],
        "earlier snapshot is not a complete leading pair",
    )
    remaining = primary["execution_order"][2 * len(done) :]
    table = reconstruct(root, primary, done)
    require(
        canonical(earlier) == canonical(prior_report(primary, done, remaining, table)),
        "different prior study, arms, steps or effects",
    )
    for name, h in hashes.items():
        # Only compare the earlier study. No reads from arbitrary archive paths.
        if name.startswith(
            ("eval/", "runs/", "merged/", "bank/", "evidence/")
        ) or name in ("protocol.json", "inputs.json", "ifeval_protocol.json"):
            p = root / name
            require(
                p.resolve().is_relative_to(root.resolve()) and file_hash(p) == h,
                "prior evidence differs from current export",
            )
    return table
