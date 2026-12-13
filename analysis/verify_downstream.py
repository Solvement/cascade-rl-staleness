"""Offline SYNTHETIC comparison with the immutable 35fa992 producer contracts."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import banks, panels, synthetic_evidence as sim
from .design import validate_protocol
from .formal import check_reference, source_join
from .inputs import document, require
from .synthetic import synthetic_plan, synthetic_protocol
from .verify_s1 import WRITER, NAME, generated, materialize, seal_and_check, SAMPLES


REV = "35fa99279641edae1006dd88c0599cd569e0ef6c"
PINS = {
    **{"cascade/" + k: v for k, v in WRITER.items()},
    "cascade/eval_contract.py": "be3228c8c79aa1d9a663c31ddd14512ef65ca8a250888e768db2eb069b024ddd",
    "cascade/formal_panel.json": "f4d9d52c258e21e61ec40266c156a6e710fd3b4cc7e5d5370ed74ae89ce81bd9",
    "cascade/eval_assets.py": "57d5c1677112f55c10c2725e7f1e587f7cec182228aee4b401bd19181314ba11",
    "cascade/kl_contract.py": "798be9c75bf2ade0fa32010e36fe56a54d664dc0dc5b7a65eb91176d03c1ada8",
    "cascade/protocol.py": "007f80461b0695d886e434420ae880f70ac21ffd1520088ad39abee4dde4f4a5",
    "cascade/math_pool.py": "e3d1ef4d5e6c93d7f80573d447aaf589cd5c5aee60a23a663fcb3fe880aa9d49",
    "hpc/data.sha256": "b67f3aecbb2e1bfcb1bd96b58422f4beedb273b6377ad96cd36003346d06a36f",
    "docs/eval.md": "64df75974abc21c9b25b9c746966015fce142cc34dc46e542550b2eac3358af4",
    "cascade/evaluate.py": "576e26d6c34f915cf3dfbedb3b845a1eefc8375a6801a76e5a4056b49adc4122",
    "cascade/kl.py": "1862ede3d0aec6b81ba89495ca3c90ed825fcdcbfdc136abae6d46bbeebf5431",
}


def load(tmp):
    for name, pin in PINS.items():
        raw = subprocess.check_output(
            ["git", "--no-replace-objects", "cat-file", "blob", REV + ":" + name],
            cwd=Path(__file__).resolve().parents[1],
        )
        require(sha256(raw).hexdigest() == pin, f"producer drift at {name}")
        path = tmp / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
    (tmp / "cascade" / "__init__.py").touch()
    require("cascade" not in sys.modules, "use a clean process")
    sys.path.insert(0, str(tmp))
    try:
        from cascade import eval_contract, kl_contract, protocol, s1_source
    finally:
        sys.path.pop(0)
    result = eval_contract, kl_contract, protocol, s1_source
    require(
        all(Path(m.__file__).parent == tmp / "cascade" for m in result),
        "wrong producer package",
    )
    return result


def coverage(engine):
    require(engine.FROZEN == panels.FROZEN, "panel contract drift")
    cases = 0
    for stage, end in panels.ENDS.items():
        for step in [0] if stage == "S1" else range(16, end + 1, 16):
            for names in (panels.FULL, panels.CORE, {"ifeval": 541}):
                try:
                    expected = engine.scope(step, stage, names)
                except ValueError:
                    expected = None
                try:
                    seen = panels.scope(names, step, stage)
                except ValueError:
                    seen = None
                require(
                    seen == ("core" if expected == "cadence" else expected),
                    "panel coverage mismatch",
                )
                cases += 1
    return dict(contract_id=engine.content_id(engine.FROZEN), default_role_cases=cases)


def bank(tmp, engine):
    require(engine.HOLDOUTS == banks.HOLDOUTS, "KL holdout pin drift")
    ref = dict(
        model_id=sha256(b"synthetic model").hexdigest(),
        formal=True,
        sources_sha256=banks.HOLDOUTS,
        max_new_tokens=2048,
        chat_template=None,
        repetition_penalty=1.0,
    )
    summary = dict(reference=ref, metrics={"math": {}, "if": {}}, step=16)
    sim.kl(tmp, summary, SAMPLES["0"])
    rows = sim.rows("if") + sim.rows("math")
    (tmp / "reference.json").write_text(json.dumps(ref), encoding="utf-8")
    (tmp / "responses.jsonl").write_bytes(sim.stream(rows))
    require(
        engine.domain_banks(ref, rows) == ref["domain_banks"]
        and engine.token_id(rows) == ref["token_sha256"],
        "independent KL bank digest mismatch",
    )
    check_reference(ref, source_id=SAMPLES["0"])
    banks.verify_archive(tmp, ref)
    for d, n, total in (("math", 4096, 16), ("if", 2048, 32)):
        summary["metrics"][d].update(
            n_active_tokens=n,
            n_responses=1024,
            forward_kl_nats_sum=total,
            forward_kl_nats_per_response=total / 1024,
            forward_kl_nats_per_active_token=total / n,
        )
    banks.score_proofs(tmp / "traces.jsonl", ref, summary["metrics"], baseline=False)
    return {
        d: dict(
            bank_id=ref["domain_banks"][d]["bank_id"],
            responses=1024,
            active_tokens=m["n_active_tokens"],
            sum_nats=m["forward_kl_nats_sum"],
        )
        for d, m in summary["metrics"].items()
    }


def freeze(tmp, writer, source):
    # Stand-in bytes exercise only provenance hashes. No weights are deserialized.
    folder = tmp / "SYNTHETIC"
    root = folder / "candidate"
    model = root / "merged"
    model.mkdir(parents=True)
    files = {"config.json": b"{}", "model.safetensors": b"SYNTHETIC"}
    for name, raw in files.items():
        (model / name).write_bytes(raw)
    mid = sim.canonical({k: sha256(v).hexdigest() for k, v in files.items()})
    sample = generated(
        0,
        document(tmp / "cascade" / "qwen3.json")["sha256"],
        str(root / "runs" / NAME),
        mid,
    )
    evidence = materialize(folder, sample, sample["expected_id"])
    issued = seal_and_check(source, evidence, sample["merge"])
    issued.update(premerge_to_reload_max_abs=0, premerge_to_reload_mean_abs=0)
    (model / "merge.json").write_text(json.dumps(issued), encoding="utf-8")
    plan = synthetic_plan(mid, "balanced")
    p = synthetic_protocol(plan)[0]
    path = tmp / "SYNTHETIC-freeze.json"
    with patch.dict(
        os.environ,
        {
            "CASCADE_S1_RUN": str(evidence.run),
            "CASCADE_S1_SOURCE_ID": sample["expected_id"],
            "CASCADE_S1_SOURCE_ID_FILE": str(evidence.expected),
        },
    ):
        pid = writer.freeze_balanced(
            path,
            stage1_id=mid,
            stage1_model=model,
            batch=8,
            shared_lr=1e-5,
            budget_ok=True,
            p1=p["p1"],
            if_cadence="full",
        )
    frozen = document(path)
    source_join(frozen, sample["expected_id"])
    require(
        pid == sha256(path.read_bytes()).hexdigest() == sim.canonical(frozen),
        "protocol digest mismatch",
    )
    plan["frozen_at_ns"] = frozen["frozen_at_ns"]
    validate_protocol(plan, frozen, pid, kind="EXPERIMENT")
    return dict(synthetic_external_pin=True, producer_freeze_matches=True)


def verify():
    with TemporaryDirectory(prefix="SYNTHETIC-35fa992-") as path:
        tmp = Path(path)
        ev, kl, protocol, source = load(tmp)
        return dict(
            kind="SYNTHETIC",
            revision=REV,
            pinned_files=len(PINS),
            panel=coverage(ev),
            domain_banks=bank(tmp, kl),
            protocol=freeze(tmp, protocol, source),
            unavailable=[
                "official benchmark and scorer bytes",
                "original KL holdout bytes",
                "real model runs",
            ],
        )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
