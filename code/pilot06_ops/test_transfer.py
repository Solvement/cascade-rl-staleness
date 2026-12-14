import json
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .transfer import BLOCK, RECEIVE, manifest, send_bundle


class TransferTests(unittest.TestCase):
    def test_restart_after_verified_chunks(self):
        with TemporaryDirectory() as work:
            data = b"a" * BLOCK + b"b" * 103

            def run(chunk, start):
                return subprocess.run(
                    [sys.executable, "-c", RECEIVE, json.dumps(manifest(data, start))],
                    input=chunk,
                    cwd=work,
                    capture_output=True,
                )

            self.assertEqual(run(data[:-4], 0).returncode, 75)
            self.assertFalse((Path(work) / "private.tar.gz").exists())
            self.assertEqual(run(b"c" * 103, 1).returncode, 77)
            result = run(data[BLOCK:], 1)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), manifest(data)[2].encode())
            self.assertEqual((Path(work) / "private.tar.gz").read_bytes(), data)

    def test_prior_failure_counts_and_ssh_only_sends_remainder(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            data = b"x" * BLOCK + b"y" * 11
            (folder / "bundle").write_bytes(data)
            stub = SimpleNamespace(
                local=folder,
                ssh=["ssh"],
                prior_interruptions=1,
                command=lambda *args, **kwargs: str(BLOCK).encode(),
            )

            def fail(args, input, **kwargs):
                resume = json.loads(shlex.split(args[-1])[-1])[-1]
                self.assertEqual(input, data[resume * BLOCK :])
                return SimpleNamespace(returncode=255, stdout=b"")

            with patch("subprocess.run", side_effect=fail) as runner:
                with self.assertRaises(RuntimeError):
                    send_bundle(stub, folder / "bundle", "/opt/pilot-0.6B")
                self.assertEqual(runner.call_count, 2)
            evidence = [
                json.loads(s)
                for s in (folder / "upload.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["interruptions"] for r in evidence], [2, 3])
            self.assertEqual([r["offset"] for r in evidence], [0, BLOCK])
