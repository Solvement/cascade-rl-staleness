"""SYNTHETIC frozen protocol tests. No study records or wall-clock substitutes."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

from .design import validate_protocol
from .records import read
from .synthetic import fixture


# Independently pinned on the complete synthetic freeze with full IF cadence.
FULL_ID = "ea47663386fa9f5adbff507f8cbf8437ca4eefc63136085c380dbdd5a68a141a"
CHANGES = {
    "design": "standard",
    "cut_level": 1,
    "i1_seeds": [1, 2, 3, 4, 6],
    "i1_seeds_per_k": 3,
    "i1_counts": [5, 3, 3, 5],
    "i2_count": 1,
    "r_count": 1,
    "if_cadence": "sparse",
    "frozen_at_ns": 2,
    "stage1_id": "f" * 64,
    "shared_lr": 5e-6,
    "batch": 16,
    "budget_ok": False,
    "grid_pp": [1, 2, 3, 4, 5],
    "p1": [],
}


def digest(p):
    return sha256(
        json.dumps(p, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class SyntheticProtocol(unittest.TestCase):
    def test_hash_and_independent_checks_cover_every_field(self):
        doc = fixture("balanced")
        plan, p = doc["plan"], doc["stage2_protocol"]
        self.assertEqual(set(p), set(CHANGES) | {"kind"})
        self.assertEqual(doc["protocol_id"], FULL_ID)
        self.assertEqual({r["protocol_id"] for r in doc["runs"]}, {FULL_ID})
        validate_protocol(plan, dict(reversed(p.items())), FULL_ID)
        for key, changed in CHANGES.items():
            missing = p.copy()
            del missing[key]
            for variant in (missing, {**p, key: changed}):
                with self.subTest(field=key, omitted=key not in variant):
                    with self.assertRaisesRegex(ValueError, "protocol hash"):
                        validate_protocol(plan, variant, FULL_ID)
                    with self.assertRaises(ValueError):
                        validate_protocol(plan, variant, digest(variant))
        embedded = dict(p, protocol_id=FULL_ID)
        with self.assertRaises(ValueError):
            validate_protocol(plan, embedded, digest(embedded))

    def test_strict_json_integers(self):
        doc = fixture("balanced")
        p = doc["stage2_protocol"]
        for key, values in {
            "cut_level": [False, 0.0],
            "i1_seeds": [[True, 2, 3, 4, 5], [1.0, 2, 3, 4, 5]],
            "i1_seeds_per_k": [True, 5.0],
            "i1_counts": [[True, 5, 5, 5], [5, 5, 5, 5.0]],
            "i2_count": [True, 2.0],
            "r_count": [True, 2.0],
            "frozen_at_ns": [True, 1.0, 0, -1],
            "batch": [8.0],
        }.items():
            for value in values:
                with self.subTest(field=key, value=value):
                    variant = {**p, key: value}
                    with self.assertRaises(ValueError):
                        validate_protocol(doc["plan"], variant, digest(variant))
                    with self.assertRaises(ValueError):
                        read(dict(doc, plan={**doc["plan"], key: value}))
        for key, value in (("k", True), ("seed", 101.0), ("step", 48.0)):
            pilot = [{**p["p1"][0], key: value}, *p["p1"][1:]]
            variant = dict(p, p1=pilot)
            with self.assertRaisesRegex(ValueError, "P1 evidence"):
                validate_protocol(doc["plan"], variant, digest(variant))

    def test_rehashed_freeze_and_each_stage(self):
        doc = fixture("balanced")
        p = doc["stage2_protocol"]
        # Rebind every ID and move the plan too. Equality with any first start fails.
        doc["plan"]["frozen_at_ns"] = p["frozen_at_ns"] = 10
        new = doc["protocol_id"] = digest(p)
        for run in doc["runs"]:
            run.update(started_ns=11, protocol_id=new)
        all_runs = doc["runs"]
        for stage in ("I1", "I2", "R"):
            run = next(r for r in all_runs if r["stage"] == stage)
            doc["runs"] = [run]
            with self.subTest(stage=stage):
                read(doc)
                run["protocol_id"] = FULL_ID
                with self.assertRaisesRegex(ValueError, "run protocol ID"):
                    read(doc)
                run["protocol_id"] = new
                for start in (9, 10):
                    run["started_ns"] = start
                    with self.assertRaisesRegex(ValueError, "follow freeze"):
                        read(doc)
        doc["runs"] = []
        for key in ("i1_seeds", "i1_counts", "i2_count", "r_count"):
            bad = {**p, key: CHANGES[key]}
            forged = dict(
                doc,
                plan={**doc["plan"], key: CHANGES[key]},
                stage2_protocol=bad,
                protocol_id=digest(bad),
            )
            with self.assertRaises(ValueError):
                read(forged)

    def test_future_clock_and_original_p1_evidence(self):
        doc = fixture("balanced")
        plan, p = doc["plan"], doc["stage2_protocol"]
        # A future freeze fails even without observed rows to constrain it.
        future = dict(p, frozen_at_ns=10**25)
        with self.assertRaises(ValueError):
            validate_protocol(dict(plan, frozen_at_ns=10**25), future, digest(future))
        # Swapping gains preserves both means and the entire grid, but changes the ID.
        first, second, *rest = p["p1"]
        swapped = dict(
            p,
            p1=[
                dict(first, gain_pp=second["gain_pp"]),
                dict(second, gain_pp=first["gain_pp"]),
                *rest,
            ],
        )
        with self.assertRaisesRegex(ValueError, "protocol hash"):
            validate_protocol(plan, swapped, FULL_ID)
        with self.assertRaisesRegex(ValueError, "run protocol ID"):
            read(dict(doc, stage2_protocol=swapped, protocol_id=digest(swapped)))
        for first_row in (
            dict(first, gain_pp=6.21),
            dict(first, seed=102),
            dict(first, complete=False),
            dict(first, collapse=True),
        ):
            variant = dict(p, p1=[first_row, second, *rest])
            with self.assertRaisesRegex(ValueError, "P1"):
                validate_protocol(plan, variant, digest(variant))

    @unittest.skipUnless(find_spec("jsonschema"), "optional schema checker")
    def test_schema_requires_the_full_freeze(self):
        from jsonschema import Draft202012Validator

        schema = json.loads(Path(__file__).with_name("input.schema.json").read_text())
        validator = Draft202012Validator(schema)
        doc = fixture("balanced")
        doc["runs"] = []
        p = doc["stage2_protocol"]
        validator.validate(doc)
        for key in CHANGES:
            with self.subTest(omitted=key):
                missing = p.copy()
                del missing[key]
                self.assertFalse(validator.is_valid(dict(doc, stage2_protocol=missing)))
        for key, value in {
            **CHANGES,
            "if_cadence": "unspecified",
            "frozen_at_ns": True,
            "batch": 32,
            "stage1_id": "missing",
            "shared_lr": 3e-5,
            "grid_pp": [1],
        }.items():
            with self.subTest(field=key):
                self.assertFalse(
                    validator.is_valid(dict(doc, stage2_protocol={**p, key: value}))
                )
        archived = fixture("v22")
        archived.update(
            runs=[],
            stage2_protocol={"cut_level": 0, "i1_seeds_per_k": 5},
            protocol_id=FULL_ID,
        )
        self.assertFalse(validator.is_valid(archived))
