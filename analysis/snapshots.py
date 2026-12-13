"""e409. A register ID identifies files. A separately retained head fixes history."""

from dataclasses import dataclass
from . import ifeval, pool
from .continuity import digest, project, regular
from .inputs import document, require, sha, string
from .ledger import folder, table
from .s1 import file_hash


def extend(before, after):
    """An earlier ordinal and each of its bytes must survive every later snapshot."""
    require(before.keys() <= after.keys(), "truncated e409 registration history")
    for key, old in before.items():
        current = after[key]
        require(
            old.items() <= current.items()
            and ("terminal.json" not in old or old == current),
            "replacement in e409 snapshot prefix",
        )


@dataclass
class Archive:
    head: str
    sequence: dict
    ids: dict
    snapshots: dict

    def precedes_main(self, register_id, entries):
        """A freeze cannot cite a snapshot already containing a post-freeze launch."""
        require(
            sha(register_id) and register_id in self.snapshots, "missing P1 snapshot"
        )
        require(
            all(
                reg["attempt_id"] not in self.snapshots[register_id]
                for _, reg, _ in entries
                if reg["cell"]["stage"] in ("I1", "R", "I2")
            ),
            "P1 cites a snapshot containing future main evidence",
        )

    def bind(self, proof, reg, terminal_id, *, through=None):
        """Reject an earlier partial table and any result from a later registration."""
        rid = proof.get("register_id")
        identity = reg["attempt_id"]
        require(
            sha(rid)
            and sha(terminal_id)
            and rid in self.sequence
            and proof.get("snapshot_id") == self.ids[rid]
            and (through is None or self.sequence[rid] <= self.sequence[through])
            and self.snapshots[rid].get(identity) == terminal_id
            and proof.get("terminal_id") == terminal_id
            and proof.get("cell_id") == reg["cell_id"]
            and proof.get("attempt_id") == identity,
            "unknown, mismatched or future e409 observation",
        )


def lineage(rows, head):
    require(sha(head) and rows, "missing independent e409 head")
    previous = None
    before, sequence, ids, snapshots = {}, {}, {}, {}
    for i, (header, entries) in enumerate(rows, 1):
        meta = project(header, ("sequence", "register_id", "previous_snapshot_id"))
        rid = meta["register_id"]
        sid = digest(meta)
        require(
            type(meta["sequence"]) is int
            and meta["sequence"] == i
            and sha(rid)
            and rid not in sequence
            and meta["previous_snapshot_id"] == previous
            and header.keys() == meta.keys(),
            "broken e409 snapshot sequence",
        )
        current = {
            reg["attempt_id"]: {p.name: file_hash(regular(p)) for p in path.iterdir()}
            for path, reg, _ in entries
        }
        extend(before, current)
        snapshots[rid] = {
            reg["attempt_id"]: digest(terminal) if terminal is not None else None
            for _, reg, terminal in entries
        }
        sequence[rid], ids[rid] = i, sid
        before, previous = current, sid
    require(previous == head, "e409 head rollback or missing latest snapshot")
    return Archive(head, sequence, ids, snapshots)


def read_snapshots(root, head):
    rows = []
    registers = folder(root / "evidence" / "registers")
    for path in registers.iterdir():
        header = document(regular(folder(path) / "snapshot.json"))
        require(
            header.get("register_id") == path.name
            and type(header.get("sequence")) is int,
            "misfiled e409 snapshot",
        )
        rows.append((header, table(path, path.name, snapshot=True)))
    rows.sort(key=lambda row: row[0]["sequence"])
    archive = lineage(rows, head)
    latest = rows[-1][1]
    current = folder(root / "evidence" / "stage2")
    indexed = {path.relative_to(path.parents[1]): path for path, _, _ in latest}
    require(
        {p.name for p in current.iterdir()} == {k.parts[0] for k in indexed}
        and {
            p.relative_to(current)
            for d in current.iterdir()
            for p in folder(d).iterdir()
        }
        == set(indexed),
        "current register and frozen e409 head disagree",
    )
    for name, path in indexed.items():
        require(
            {p.name: file_hash(regular(p)) for p in folder(current / name).iterdir()}
            == {p.name: file_hash(regular(p)) for p in path.iterdir()},
            "altered current Stage-2 evidence",
        )
    return archive, latest


def score_evidence(directory, proof, wins):
    require(
        isinstance(proof, dict)
        and proof.get("summary_sha256")
        == file_hash(regular(directory / "summary.json"))
        and proof.get("traces_sha256") == file_hash(regular(directory / "traces.jsonl"))
        and type(proof.get("math_correct")) is int
        and proof["math_correct"] == wins,
        "P1 summary, trace bytes or MATH-500 count mismatch",
    )


def pilot_evidence(path, spec, root, archive, main, first, selected, out):
    """Check the four raw step-48 panels and their ordered baseline before accepting G*."""
    from .e0 import evaluation

    proof = main.get("p1_evidence")
    require(
        isinstance(proof, dict)
        and proof.get("protocol_id") == first["protocol_id"]
        and proof.get("stage1_id") == out["s1_id"]
        and proof.get("s1_source_id") == out["merge"]["s1_source_id"]
        and sha(proof.get("register_id"))
        and sha(proof.get("snapshot_id"))
        and archive.ids.get(proof["register_id"]) == proof["snapshot_id"],
        "missing or mismatched P1 selection freeze",
    )
    first.update(register_id=proof["register_id"], snapshot_id=proof["snapshot_id"])
    baseline = out["s1"]["math_correct"]
    require(
        out["s1"]["eval_evidence"].get("panel_role") == "full",
        "P1 needs the full S1 baseline",
    )
    score_evidence(
        path.parent / spec["s1"]["evaluation"], proof.get("baseline"), baseline
    )
    locations = spec.get("p1_evals")
    cells = proof.get("cells")
    require(
        isinstance(cells, list)
        and len(cells) == 4
        and isinstance(locations, list)
        and len(locations) == 4
        and all(string(p) for p in locations),
        "P1 requires four ordered original evaluations",
    )
    shared = dict(
        formal=True, model_id=out["s1_id"], s1_source_id=proof["s1_source_id"]
    )
    if ifeval.ID in out:
        shared[ifeval.ID] = out[ifeval.ID]
        ifeval.bind(out["s1"]["eval_evidence"], shared[ifeval.ID])
    ifeval.check_mentions(
        shared.get(ifeval.ID), main, proof, proof.get("baseline"), *cells
    )
    require(
        isinstance(main.get("p1"), list) and len(main["p1"]) == 4,
        "P1 requires four ordered gate rows",
    )
    for key, meta, relative, row in zip(
        pool.PILOT, cells, locations, main["p1"], strict=True
    ):
        reg = selected[key]
        final = first["cells"][pool.name(key)]["attempts"][-1]
        run = root / "runs" / reg["run_name"]
        directory = path.parent / relative
        require(
            isinstance(meta, dict)
            and isinstance(row, dict)
            and digest([meta.get("k"), meta.get("seed")])
            == digest(key[1:])
            == digest([row.get("k"), row.get("seed")])
            and meta.get("register_id") == proof["register_id"]
            and meta.get("snapshot_id") == proof["snapshot_id"],
            "P1 cell order mismatch",
        )
        archive.bind(meta, reg, final["terminal_id"], through=first["register_id"])
        cp = run / "checkpoint-48"
        record = document(cp / "checkpoint.json")
        require(
            meta.get("metrics_sha256") == file_hash(run / "metrics.jsonl")
            and meta.get("checkpoint_sha256")
            == digest({f.name: file_hash(regular(f)) for f in cp.iterdir()})
            and meta.get("adapter_id") == record["adapter_id"],
            "P1 metric or checkpoint mismatch",
        )
        adapter = record["adapter"]
        shared["adapter", adapter] = record["adapter_id"]
        try:
            point = evaluation(directory, adapter, shared, stage="P1")
        except KeyError as exc:
            raise ValueError("incomplete P1 raw panel") from exc
        evidence = point["eval_evidence"]
        require(
            evidence["step"] == 48
            and evidence["panel_role"] == "full"
            and evidence.get("register_id") == meta["register_id"],
            "P1 endpoint or register mismatch",
        )
        archive.bind(evidence, reg, final["terminal_id"], through=first["register_id"])
        wins = point["math_correct"]
        score_evidence(directory, meta, wins)
        expected = dict(
            k=key[1],
            seed=key[2],
            step=48,
            lr=main["shared_lr"],
            gain_pp=(wins - baseline) / 5,
            collapse=final["collapse"] is not None,
            complete=final["outcome"] == "complete",
        )
        require(
            digest(row) == digest(expected),
            "P1 gate differs from raw MATH-500 or reward evidence",
        )
