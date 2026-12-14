"""SYNTHETIC streams only. No model data, credentials or live receipts."""

import gzip
from hashlib import sha256
import io
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from pilot06_analysis.common import canonical, read
from pilot06_analysis.report import analyze
from pilot06_analysis.synthetic import arm, fixture, put, start

from .prefix import recover, stream_hashes
from .transitions import Rejected


def checksum(data):
    return sha256(data).hexdigest()


def archive(payload):
    result = io.BytesIO()
    with tarfile.open(fileobj=result, mode="w:gz", compresslevel=1) as tar:
        for name, data in payload.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    return result.getvalue()


class SingleOpen:
    def __init__(self, data):
        self.stream = io.BytesIO(data)

    def open(self, mode):
        if self.stream.closed or mode != "rb":
            raise AssertionError("archive was reopened or modified")
        return self.stream


class Prefix(unittest.TestCase):
    def test_one_stream_through_footer_and_suffix(self):
        record = b"SYNTHETIC"
        data = archive({"example.json": record})
        pin = checksum(data)
        self.assertEqual(
            stream_hashes(SingleOpen(data), pin), {"example.json": checksum(record)}
        )
        # Gzip tolerates zero padding. The independent digest must still cover it.
        suffix = data + b"\0" * (2**20 + 1)
        with self.assertRaisesRegex(Rejected, "digest"):
            stream_hashes(SingleOpen(suffix), pin)
        second = data + gzip.compress(b"hidden tar payload")
        with self.assertRaisesRegex(Rejected, "after tar"):
            stream_hashes(SingleOpen(second), checksum(second))
        with self.assertRaises(EOFError):
            stream_hashes(SingleOpen(data[:-1]), checksum(data[:-1]))

    def test_strict_inventory_with_later_failure(self):
        # Activate only the stricter inventory branch at recover's internal boundary.
        # The plan and all panels remain labelled SYNTHETIC; never a live CLI run.
        workspace = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(workspace.cleanup)
        work = Path(workspace.name)
        root = work / "SYNTHETIC"
        plan = fixture(root, 2, sparse=True)
        stage = start(root, plan)
        for k in (4, 1):
            arm(root, plan, *stage, k, 1)
        before = analyze(root, synthetic=True)
        prior = work / "SYNTHETIC-prior.json"
        arm(root, plan, *stage, 4, 2)
        failed = root / "runs/I1-k4-s2/terminal.json"
        put(failed, dict(read(failed), returncode=1, status="algorithm_outcome"))
        current = analyze(root, synthetic=True)
        self.assertEqual(current["completed_pairs"], [])
        self.assertNotIn("partial_effects", current)
        self.assertEqual(before["completed_pairs"], [1])
        for report in (before, current):
            report["synthetic"] = False  # branch selector, still kind=SYNTHETIC
            for run in report["runs"].values():
                run.pop("cost_usd", None)
        put(prior, before)

        payload = {}
        for item in (
            "protocol.json",
            "evidence/freeze.json",
            "inputs.json",
            "evidence/e535-source.json",
        ):
            if not (root / item).exists():
                put(root / item, dict(kind="SYNTHETIC"))
            payload[item] = (root / item).read_bytes()
        weights = b"SYNTHETIC merged weights"
        put(
            root / "merged/merge.json",
            dict(model_sha256={"model.safetensors": checksum(weights)}),
        )
        folders = ["bank", "merged", "eval/base/000", "eval/S1/000", "runs/S1"]
        for k in (4, 1):
            folders.append(f"runs/I1-k{k}-s1")
            folders.extend(f"eval/I1-k{k}-s1/{t}" for t in ("016", "144"))
        for folder in folders:
            directory = root / folder
            files = {
                p.name: p.read_bytes()
                for p in directory.iterdir()
                if p.is_file() and p.name != "terminal.json"
            }
            if folder == "merged":
                files["model.safetensors"] = weights
            if folder.startswith("runs/"):
                last = 96 if folder == "runs/S1" else 144
                for step in range(8, last + 1, 8):
                    for name in (
                        "checkpoint.json",
                        "adapter_config.json",
                        "adapter_model.safetensors",
                        "optimizer.pt",
                        "trainer_state.json",
                        "rng_state.pth",
                        "scheduler.pt",
                        "cascade_rollout.pt",
                    ):
                        files[f"checkpoint-{step}/{name}"] = canonical(
                            ["SYNTHETIC", folder, step, name]
                        )
            proof = canonical(["SYNTHETIC", folder])
            terminal = f"{folder}/terminal.json"
            put(
                root / terminal,
                dict(
                    kind="SYNTHETIC",
                    status="complete",
                    returncode=0,
                    files={name: checksum(data) for name, data in files.items()},
                    evidence={"proof.json": checksum(proof)},
                ),
            )
            payload[terminal] = (root / terminal).read_bytes()
            payload[f"evidence/{folder}/proof.json"] = proof
            payload.update({f"{folder}/{name}": data for name, data in files.items()})

        def restore():
            data = archive(payload)
            return recover(root, current, prior, SingleOpen(data), checksum(data))

        table = restore()
        self.assertEqual(table, before["partial_effects"])
        self.assertEqual(table["pairs"][0]["if_loss_k4_minus_k1"]["count"], 2)
        self.assertEqual(read(failed)["status"], "algorithm_outcome")
        for name in (
            "merged/model.safetensors",
            "runs/I1-k1-s1/checkpoint-144/optimizer.pt",
            "evidence/runs/S1/proof.json",
            "runs/S1/checkpoint-8/adapter_model.safetensors",
        ):
            with self.subTest(absent=name):
                original = payload.pop(name)
                with self.assertRaisesRegex(Rejected, "inventory"):
                    restore()
                payload[name] = original
        # Omitting the same required file in the stream AND terminal is also invalid.
        name = "checkpoint-8/rng_state.pth"
        meta = "runs/I1-k4-s1/terminal.json"
        altered = read(root / meta)
        del altered["files"][name]
        del payload[f"runs/I1-k4-s1/{name}"]
        put(root / meta, altered)
        payload[meta] = (root / meta).read_bytes()
        with self.assertRaisesRegex(Rejected, "training payload"):
            restore()
