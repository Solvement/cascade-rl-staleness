"""Offline integration against pinned Git blobs. Run as a standalone Python 3.11+ process."""

import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

from .e0 import convert, diagnostic
from .inputs import document, require
from .report import analyze
from .test_e0 import lines, update, write
from .formal import HOLDOUTS, SOURCE_ID

REV = "12e5987eea0289bac1e2627bc1bcd4e0861ee353"


AUDIT_HASHES = {
    "g0/74165-v1-R": "fefb22c5a41632f171af5da466cfc9152c57e240ca2aef2e2c13ed8957a09b95",
    "trace-k1": "14d12e6f3a8e8c9889c6edb272780301d5439319e20b8da9a0ffc01df2e19443",
    "trace-k8": "3726e73a5bf8cb844dfb8527962a9bde7d41b79a1205de242d340ee5d0153783",
    "trace-repeat": "05f7d815c33661ed6c8a037a3da5ef301c7ce77876e1e5ef3c8c29103deda141",
}


def blob(path):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "cat-file", "blob", f"{REV}:{path}"],
        cwd=Path(__file__).resolve().parents[1],
    )


def diagnostics(folder):
    source = json.loads(blob("cascade/qwen3.json"))["sha256"]
    source_id = sha256(
        json.dumps(source, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    require(
        source_id
        == SOURCE_ID
        == json.loads(blob("docs/g0/74511-offline-merge.json"))["source_id"],
        "pinned merge source ID mismatch",
    )
    results = {"merge_source_id": source_id}
    for name, expected in AUDIT_HASHES.items():
        path = folder / "metrics.jsonl"
        path.write_bytes(blob(f"docs/{name}.jsonl"))
        audit = diagnostic(path)
        require(audit["input_sha256"] == expected, "pinned diagnostic hash mismatch")
        rows = audit["observations"]
        require(
            len(rows) == (10 if name.startswith("g0") else 16)
            and not audit["duplicates"],
            "unexpected diagnostic coverage",
        )
        if name.startswith("g0"):
            recheck = json.loads(blob("docs/g0/74165-recheck.json"))
            for batch in recheck["rollouts"]:
                observed = rows[batch["first_step"] - 1]
                require(
                    observed["reward"]
                    == batch["raw_reward_sum"] / batch["fresh_responses"]
                    and not batch["disagreements"]
                    and "reward_count" not in observed,
                    "v1 recheck inconsistent",
                )
        else:
            require(
                set(audit["missing_fields"]) == {"stage", "model_id"}
                and sum(r["reward_count"] for r in rows) == 256,
                "unexpected CPU trace",
            )
        results[name] = {
            "rows": len(rows),
            "missing": sorted(audit["missing_fields"]),
            "sha256": audit["input_sha256"],
        }
    return results


class FakeEngine:
    def __init__(self, model, adapter, **kwargs):
        self.adapter = adapter
        self.tokenizer = NS(
            apply_chat_template=lambda messages, **kw: [int(messages[0]["content"])]
        )

    def generate(self, inputs, *, n=1, **kwargs):
        for (i,) in inputs:
            # Synthetic MATH keys start at 1000. Two closing markers test final-answer handling.
            passes = (
                i < (399 if self.adapter else 400)
                if i < 1000
                else i < (1204 if self.adapter else 1200)
            )
            text = (
                "discard</think>discard</think> " + ("pass" if passes else "fail") + " "
            )
            yield NS(
                outputs=[
                    NS(
                        index=j,
                        text=text,
                        token_ids=[5, 6, 7] if i >= 3000 else [5, 6],
                        finish_reason="stop",
                        stop_reason=None,
                    )
                    for j in range(n)
                ]
            )


def fake_strict(example, answers):
    answer = answers[example[2]]
    require(answer in ("pass", "fail"), "unstripped text reached scorer")
    return NS(
        follow_all_instructions=answer == "pass",
        follow_instruction_list=[True, answer == "pass"],
    )


def simulated(folder):
    # Import only these pinned, pure-Python modules into this standalone process.
    package = folder / "cascade"
    package.mkdir()
    (package / "__init__.py").touch()
    for file in (
        "eval_assets.py",
        "eval_backend.py",
        "eval_timing.py",
        "evaluate.py",
        "kl.py",
        "kl_contract.py",
        "protocol.py",
        "lag_metrics.py",
        "provenance.py",
        "qwen3.json",
    ):
        (package / file).write_bytes(blob("cascade/" + file))
    (folder / "hpc").mkdir()
    (folder / "hpc" / "data.sha256").write_bytes(blob("hpc/data.sha256"))
    sys.path.insert(0, str(folder))
    from cascade import evaluate, kl, provenance as p, protocol, lag_metrics

    require(kl.contract.HOLDOUTS == HOLDOUTS, "pinned holdout hashes changed")
    model, run, bank = folder / "model", folder / "training", folder / "bank"
    write(model / "config.json", {"kind": "SYNTHETIC"})
    (model / "model.safetensors").write_bytes(b"SYNTHETIC placeholder bytes")
    fingerprint = p.model_fingerprint(model)
    config = dict(
        protocol="2.1",
        stage="I1",
        domain="math",
        seed=1,
        k=1,
        beta=0,
        repeat=False,
        full=False,
        batch=8,
        data_sha256="d" * 64,
        model_sha256=fingerprint,
        model_id=p.content_id(fingerprint),
    )
    from .synthetic import synthetic_plan

    config["learning_rate"] = 1e-5
    plan = synthetic_plan(config["model_id"])
    pilot = [
        dict(
            k=k,
            seed=s,
            gain_pp=plan["p1_step48_means_pp"][str(k)],
            lr=1e-5,
            complete=True,
            collapse=False,
            step=48,
        )
        for k in (1, 8)
        for s in (101, 102)
    ]
    frozen = dict(
        stage1_id=config["model_id"],
        batch=8,
        shared_lr=1e-5,
        cut_level=0,
        p1=pilot,
        budget_ok=True,
        grid_pp=protocol.p1_gate(pilot, 1e-5, True)["grid_pp"],
    )
    require(
        list(protocol.design(frozen)["I1"].values()) == plan["i1_counts"],
        "incompatible producer design",
    )
    write(folder / "protocol.json", frozen)
    config["protocol_id"] = p.content_id(frozen)
    write(
        model / "merge.json",
        dict(
            model_id=config["model_id"],
            source_id=SOURCE_ID,
            merged_to_reload_max_abs=0,
            repeat_max_abs=0,
            premerge_to_reload_max_abs=0.002,
            premerge_to_reload_mean_abs=0.001,
        ),
    )
    protocol.validate_stage2(
        NS(
            **{
                **config,
                "protocol": folder / "protocol.json",
                "model": model,
                "stage1_id": config["model_id"],
                "steps": 144,
                "save_steps": 8,
                "length": 2048,
            }
        )
    )
    write(run / "run.json", config)
    for step in (8, 16):
        checkpoint = run / f"checkpoint-{step}"
        write(checkpoint / "adapter_config.json", {"kind": "SYNTHETIC"})
        (checkpoint / "adapter_model.bin").write_bytes(
            f"SYNTHETIC placeholder {step}".encode()
        )
        write(
            checkpoint / "checkpoint.json",
            p.checkpoint_record(checkpoint, step, config),
        )
    # Use real execution and resume writers. Simulate a failure after the first evaluation.
    for resume, error in (
        (None, FloatingPointError),
        (run / "checkpoint-8", RuntimeError),
    ):
        try:
            with p.execution(run, config, 144, resume):
                raise error("SYNTHETIC")
        except error:
            pass
    observations = [
        dict(
            update(t, 1),
            model_id=config["model_id"],
            **lag_metrics.fields([t, 1, t + 1, 2, 2], 99),
        )
        for t in range(1, 17)
    ]
    lines(run / "metrics.jsonl", observations)
    assets = folder / "assets"
    assets.mkdir()
    lines(
        assets / "ifeval.jsonl",
        [
            dict(
                key=i,
                id=str(i),
                prompt=str(i),
                instruction_ids=["a", "b"],
                kwargs=[{}, {}],
            )
            for i in range(541)
        ],
    )
    lines(
        assets / "math500.jsonl",
        [dict(id=str(i), prompt=str(i + 1000), target="pass") for i in range(500)],
    )
    names = ["ifeval", "math500"]
    write(
        assets / "manifest.json",
        {"benchmarks": {n: p.file_sha256(assets / f"{n}.jsonl") for n in names}},
    )
    holdout = folder / "holdout.jsonl"
    lines(holdout, [dict(prompt=str(i + 2000)) for i in range(256)])
    if_holdout = folder / "if_holdout.jsonl"
    lines(if_holdout, [dict(prompt=str(i + 3000)) for i in range(256)])
    common = dict(
        model=model,
        seed=42,
        max_new_tokens=2048,
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        batch_size=64,
        chat_template=None,
    )
    evaluate.VLLM = kl.VLLM = FakeEngine
    evaluate.strict_scorer = lambda *args: NS(
        InputExample=lambda *args: args, test_instruction_following_strict=fake_strict
    )
    with patch.dict(sys.modules, {"torch": NS(cuda=NS(is_available=lambda: False))}):
        kl.sample_reference(
            NS(
                **common,
                output_dir=bank,
                domains=["math", "if"],
                math_holdout=holdout,
                if_holdout=if_holdout,
                num_prompts=256,
                responses_per_prompt=4,
            )
        )
    checks = []
    for adapter in (None, checkpoint):
        ev, score = folder / f"eval-{len(checks)}", folder / f"kl-{len(checks)}"

        def policy(model, device, adapter):
            def values(row, size):
                if not adapter:
                    return [0.0] * len(row["response_token_ids"])
                return [0.125, 0.375] if row["domain"] == "math" else [0.25, 0.5, 0.75]

            return NS(paired_scores=values)

        with patch.dict(
            sys.modules,
            {
                "cascade.rewards": NS(score_math=lambda x, y: x == y),
                "cascade.eval_kl": NS(TransformersPolicy=policy),
                "torch": NS(),
            },
        ):
            evaluate.evaluate(
                NS(
                    **common,
                    assets_dir=assets,
                    adapter=adapter,
                    output_dir=ev,
                    benchmarks=names,
                    limit=None,
                    baseline_summary=None,
                )
            )
            kl.score_checkpoint(
                NS(
                    device="cpu",
                    domains=["math", "if"],
                    reference_dir=bank,
                    current_adapter=adapter,
                    logit_chunk_size=128,
                    output_dir=score,
                )
            )
        checks.append(dict(evaluation=ev.name, kl=score.name))
    path = folder / "SYNTHETIC.json"
    write(
        path,
        dict(
            kind="SYNTHETIC",
            schema="cascade-e0-1",
            s1=checks[0],
            plan=plan,
            protocol="protocol.json",
            protocol_id=config["protocol_id"],
            merge="model/merge.json",
            runs=[dict(training=run.name, evals=[dict(step=16, **checks[1])])],
        ),
    )
    export = convert(path)
    out = analyze(export)
    point = out["runs"][0]["points"][1]
    lag = out["runs"][0]["systems"]["by_lag"]["0"]
    require(
        all(
            lag[key] == value
            for key, value in lag_metrics.by_lag(observations)[0].items()
        ),
        "M6 differs from pinned producer",
    )
    require(out["protocol_id"] == config["protocol_id"], "producer protocol ID changed")
    require(
        export["schema"] == "cascade-v2.2-1"
        and len(export["missing_arms"]) == 17
        and export["runs"][0]["status"] == "crashed"
        and out["runs"][0]["failed"]
        and out["H1"]["status"] == "unavailable"
        and point["loss"] == 100 / 541
        and point["gain"] == 0.8
        and point["kl"] == 0.25
        and point["kl_if"] == 0.5
        and point["forward_kl"]["if"]["n_active_tokens"] == 3072
        and point["forward_kl"]["math"]["n_active_tokens"] == 2048
        and point["transitions_from_s1"]["10"] == 1
        and export["runs"][0]["evals"][0]["adapter_id"]
        == document(checkpoint / "checkpoint.json")["adapter_id"],
        "unexpected integration result",
    )
    # The pinned historical protocol predates a source ID. Relabeling the
    # envelope must now fail at the freeze, before any score can be imported.
    write(path, dict(document(path), kind="EXPERIMENT"))
    try:
        convert(path)
    except ValueError as exc:
        require(
            str(exc) == "missing frozen protocol S1 source ID",
            "unexpected formal rejection",
        )
    else:
        raise ValueError("diagnostic scores incorrectly accepted as formal")
    return {
        "formal_relabel_rejected": True,
        "G_P1": plan["gain_levels_pp"][-1],
        "clip_upper_count": lag["clip_upper_count"],
        "reward_count": lag["reward_count"],
        "terminal": "crashed",
        "H1": "unavailable",
        "step": 16,
        "if_loss_pp": point["loss"],
        "math_gain_pp": point["gain"],
        "kl_nats_per_token": point["kl"],
        "if_kl_nats_per_token": point["kl_if"],
    }


if __name__ == "__main__":
    with TemporaryDirectory(prefix="SYNTHETIC-E0-") as tmp:
        folder = Path(tmp)
        print(
            json.dumps(
                {
                    "kind": "DIAGNOSTIC_ONLY",
                    "revision": REV,
                    "artifacts": diagnostics(folder),
                }
            )
        )
        print(
            json.dumps(
                {"kind": "SYNTHETIC", "revision": REV, "integration": simulated(folder)}
            )
        )
