"""SYNTHETIC schedule, P1, freeze and reloaded-reference checks."""

import copy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .design import levels_from_p1
from .e0 import convert
from .records import read
from .synthetic import fixture, synthetic_plan
from .test_e0 import make, write, MODEL_ID, lines


class FrozenPlan(unittest.TestCase):
    def test_frozen(self):
        self.assertEqual(
            levels_from_p1({"1": 7.2, "8": 3.79}), [0.74, 1.48, 2.22, 2.96, 3.7]
        )
        doc = fixture("v22")
        for obj, key, value in (
            (doc, "plan", None),
            (doc["plan"], "gain_levels_pp", [1.2, 2.5, 3.8, 5.1, 6.4]),
            (doc["plan"], "design", "capacity"),
            (doc["plan"], "batch", 32),
            (doc["plan"], "i2_count", 0),
            (doc["plan"], "frozen_at_ns", 2),
            (doc["runs"][0], "batch", 16),
            (doc["runs"][-1], "learning_rate", 5e-6),
            (doc["merge"], "model_id", "b" * 64),
            (doc["merge"], "premerge_to_reload_max_abs", None),
            (doc["s1"], "model_id", "b" * 64),
            (doc["plan"], "s1_gate_model_id", "b" * 64),
            (doc["runs"][0], "model_id", "b" * 64),
            (doc["runs"][-1], "s1_id", "b" * 64),
            (doc["kl_reference"], "model_id", "b" * 64),
        ):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = value
                with self.assertRaises(ValueError):
                    read(doc)
                obj[key] = old
        doc["runs"].append(copy.deepcopy(doc["runs"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read(doc)

    def test_sizes_and_all_rates(self):
        for mode, n, i2 in (
            ("standard", 16, 2),
            ("capacity", 14, 1),
            ("final_cut", 11, 1),
        ):
            doc = fixture("v22", design=mode, i2=i2)
            for lr in (1e-5, 2e-5, 5e-6):
                for obj in [doc["plan"], *doc["runs"]]:
                    obj.update(learning_rate=lr, batch=16)
                    for update in obj.get("updates", []):
                        update["responses"] = 128
                self.assertEqual(sum(r["complete"] for r in read(doc).values()), n + i2)
        self.assertEqual(len(read(fixture())), 14)
        with self.assertRaises(ValueError):
            fixture("v22", design="final_cut", i2=2)

    def test_protocol_binding(self):
        doc = fixture("v22")
        plan = doc["plan"]
        p = doc["stage2_protocol"] = dict(
            stage1_id=doc["s1_id"],
            batch=8,
            shared_lr=1e-5,
            cut_level=0,
            budget_ok=True,
            grid_pp=plan["gain_levels_pp"],
            p1=[
                dict(
                    k=k,
                    seed=s,
                    lr=1e-5,
                    complete=True,
                    collapse=False,
                    step=48,
                    gain_pp=plan["p1_step48_means_pp"][str(k)],
                )
                for k in (1, 8)
                for s in (101, 102)
            ],
        )

        def bind():
            doc["protocol_id"] = sha256(
                json.dumps(p, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            for run in doc["runs"]:
                run["protocol_id"] = doc["protocol_id"]

        bind()
        read(doc)
        doc["runs"][1]["protocol_id"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "run protocol ID"):
            read(doc)
        p["cut_level"] = 2
        with self.assertRaisesRegex(ValueError, "protocol hash"):
            read(doc)
        bind()
        with self.assertRaisesRegex(ValueError, "cut evidence"):
            read(doc)
        p["cut_level"] = 0
        p["p1"][0]["gain_pp"] = 3
        bind()
        with self.assertRaisesRegex(ValueError, "arm mean"):
            read(doc)

    def test_sparse_brackets(self):
        doc = fixture("v22", cadence="sparse")
        runs = read(doc)
        self.assertIsNone(runs["I1", 1, 1]["points"][8]["kl_if"])
        for step in [16, 32, 48, 96, 112, 144]:
            pair = doc["runs"][0]["evals"][step // 16 - 1]["forward_kl"]
            value = pair.pop("if")
            with self.assertRaisesRegex(ValueError, "IF KL|if forward KL"):
                read(doc)
            pair["if"] = value
        doc["plan"]["if_cadence"] = "full"
        with self.assertRaises(ValueError):
            read(doc)

    def test_convert_sparse(self):
        with TemporaryDirectory(prefix="SYNTHETIC-") as tmp:
            folder = Path(tmp)
            path = make(folder, True)
            spec = json.loads(path.read_text())
            spec.update(
                plan=synthetic_plan(MODEL_ID, "capacity", 1, "sparse"),
                merge="merge.json",
            )
            write(path, spec)
            write(
                folder / "merge.json",
                dict(
                    model_id=MODEL_ID,
                    premerge_to_reload_mean_abs=0.001,
                    premerge_to_reload_max_abs=0.003,
                ),
            )
            for k in (1, 8):
                base = folder / f"fake-{k}"
                conf = base / "run.json"
                write(conf, dict(json.loads(conf.read_text()), learning_rate=1e-5))
                event = base / "events.jsonl"
                start, end = [
                    json.loads(line) for line in event.read_text().splitlines()
                ]
                start["started_ns"] = end["started_ns"] = 2
                end["ended_ns"] = 3_000_000_002
                lines(event, [start, end])
                write(base / "execution.json", end)

            def strip_if(step):
                p = folder / f"fake-1-{step}-kl" / "summary.json"
                data = json.loads(p.read_text())
                del data["metrics"]["if"]
                write(p, data)

            # With gain 0.8 per checkpoint the final crossing is exactly step 128.
            strip_if(64)  # step 64 is a left bracket at 3.84
            with self.assertRaisesRegex(ValueError, "matched IF KL"):
                convert(path)
            from .test_e0 import checkpoint

            checkpoint(folder, 64, 1)
            # Reduce P1 horizon so step 128 is outside the matched grid.
            spec["plan"].update(
                p1_step48_means_pp={"1": 4, "8": 5},
                gain_levels_pp=[0.8, 1.6, 2.4, 3.2, 4],
            )
            write(path, spec)
            strip_if(128)
            out = convert(path)
            self.assertEqual(len(out["missing_arms"]), 13)
            self.assertEqual(out["runs"][0]["wall_seconds"], 3)
            self.assertTrue(read(out)["I1", 1, 1]["complete"])
            write(conf, dict(json.loads(conf.read_text()), learning_rate=2e-5))
            with self.assertRaisesRegex(ValueError, "learning rate"):
                convert(path)

    @unittest.skipUnless(find_spec("jsonschema"), "optional schema checker")
    def test_schema(self):
        from jsonschema import Draft202012Validator

        schema = json.loads(Path(__file__).with_name("input.schema.json").read_text())
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        for doc in (fixture(), fixture("dual"), fixture("v22", cadence="sparse")):
            doc["runs"] = doc["runs"][:1]
            validator.validate(doc)
        doc["plan"]["if_cadence"] = "full"
        self.assertFalse(validator.is_valid(doc))
        del doc["plan"]
        self.assertFalse(validator.is_valid(doc))
