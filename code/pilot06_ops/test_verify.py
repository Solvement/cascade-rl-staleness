"""Check release using inert binary fixtures. No machine connection or model execution."""

from pathlib import Path
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch
from .bundle import digest, record
from .verify import verify_full
from .transport import Pod


class TestVerify(unittest.TestCase):
    def build(self, base, broken):
        root = base / "raw"
        root.mkdir()
        record(root / "inputs.json", dict(synthetic=True))
        for name in ("I1-k1-s1", "S1", "I1-k4-s1", "eval"):
            p = root / "smoke" / name
            e = root / "evidence" / "smoke" / name
            p.mkdir(parents=True)
            e.mkdir(parents=True)
            record(e / "registration.json", {})
            record(p / "timing.json", {})
            if name != "eval":
                d = p / "checkpoint-8"
                d.mkdir()
                for f in (
                    "checkpoint.json",
                    "adapter_config.json",
                    "adapter_model.safetensors",
                    "optimizer.pt",
                    "trainer_state.json",
                    "rng_state.pth",
                    "scheduler.pt",
                    "cascade_rollout.pt",
                ):
                    (d / f).write_bytes(b"fixture")
            files = {
                f.relative_to(p).as_posix(): digest(f)
                for f in p.rglob("*")
                if f.is_file()
            }
            record(
                p / "terminal.json",
                dict(
                    status="complete",
                    returncode=0,
                    files=files,
                    evidence={"registration.json": digest(e / "registration.json")},
                ),
            )
        if broken:
            (root / "smoke/S1/checkpoint-8/adapter_model.safetensors").write_bytes(
                b"altered"
            )
        path = base / "snapshot-timing.tar.gz"
        with tarfile.open(path, "x:gz") as tf:
            for f in root.rglob("*"):
                if f.is_file():
                    tf.add(f, arcname=f.relative_to(root).as_posix(), recursive=False)
        return dict(name=path.name, sha256=digest(path), weights=True)

    def test_inert_cpu_fixture(self):
        for broken in [False, True]:
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                receipt = self.build(p, broken)
                args = (p, receipt, p, "timing_only", [], {}, time.time() + 30)
                if broken:
                    with self.assertRaisesRegex(ValueError, "inventory"):
                        verify_full(*args)
                else:
                    r = verify_full(*args)
                    self.assertTrue(r["release_verified"])
                    self.assertEqual(r["analysis"], "timing_only")

    def test_connection_loss_only_polls(self):
        pod = Pod(dict(gpu="A40", pod_id="example1", ip="8.8.8.8", port=22), None)
        with (
            patch.object(pod, "renew"),
            patch("time.sleep"),
            patch.object(
                pod,
                "command",
                side_effect=[b"", RuntimeError("disconnected"), b"pending", b"0"],
            ) as remote,
        ):
            pod.run("test", ["echo", "test"], 300)
        commands = [c.args[0] for c in remote.call_args_list]
        self.assertEqual(sum("nohup " in c for c in commands), 1)
        self.assertIn("timeout", commands[0])
        self.assertTrue(all("test.done" in c for c in commands[1:]))
