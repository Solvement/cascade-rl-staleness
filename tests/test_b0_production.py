import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cascade import b0, b0_assets as assets, b0_production as prod


class Checker:
    @staticmethod
    def InputExample(key, ids, prompt, kwargs):
        return SimpleNamespace(prompt=prompt, ids=ids)

    @staticmethod
    def test_instruction_following_strict(example, answers):
        answer = answers[example.prompt]
        decisions = [answer.startswith("Hello"), answer.endswith(".")]
        return SimpleNamespace(follow_instruction_list=decisions, follow_all_instructions=all(decisions))


@pytest.fixture
def tiny():
    rows = [{"key": key, "prompt": f"prompt {key}", "instruction_ids": ["first", "last"],
             "kwargs": [{}, {}], "prompt_token_ids": [key], "max_new_tokens": b0.CONTEXT - 1}
            for key in (7, 19)]
    return ({"revision": b0.MODEL_REVISION, "prompt_keys": [7, 19]},
            {stage: rows for stage in prod.STAGES}, Checker)


def test_contract_pins_seeds_and_native_templates():
    assert prod.STAGES == ("SFT", "RLHF", "IFRL", "MathRL")
    assert prod.passes("sample") == tuple(range(1101, 1109))
    assert prod.passes("both") == (*prod.passes("sample"), None)
    assert prod.passes("greedy") == (None,)
    assert assets.PINS["revision"] == "9b379bd8f8ecb1feb19825efefe319bd30d8a223"
    stages = assets.PINS["stages"]
    assert [len(stages[s]["shards"]) for s in prod.STAGES] == [2, 4, 4, 4]
    assert len({entry["sha256"] for s in stages.values() for entry in s["shards"].values()}) == 14
    assert len({s["files"]["tokenizer_config.json"] for s in stages.values()}) == 2
    for invalid in (1100, 1109, 1101.0, False):
        with pytest.raises(ValueError):
            prod.sampling(invalid, 50)


def test_wrong_shard_rejected_before_engine(tmp_path, monkeypatch):
    path = assets.model_dir(tmp_path, "SFT")
    path.mkdir(parents=True)
    (path / next(iter(assets.PINS["stages"]["SFT"]["shards"]))).write_bytes(b"fake")
    monkeypatch.setattr(b0, "make_engine", lambda *_: pytest.fail("must never load weights"))
    with pytest.raises(ValueError, match="shard"):
        prod.start_stage(tmp_path, "SFT", [])
    file = path / "x"
    file.write_bytes(b"1")
    with pytest.raises(ValueError, match="shard"):
        assets.check_weights(path, {"x": {"bytes": 1, "sha256": "0" * 64}})


def test_generation_with_fake_v0_and_unequal_verdicts(tiny, monkeypatch):
    class Params(SimpleNamespace):
        def clone(self):
            return copy.deepcopy(self)

        def update_from_generation_config(self, config, native):
            self.all_stop_token_ids = {config["eos_token_id"], native}

    class Engine:
        llm_engine = SimpleNamespace(
            input_preprocessor=SimpleNamespace(get_eos_token_id=lambda _: b0.EOS),
            generation_config_fields={"eos_token_id": b0.PAD, "max_new_tokens": 2048})

        def generate(self, inputs, options, use_tqdm):
            assert all(p.max_tokens == 32767 and not p.stop and not p.stop_token_ids
                       and p.top_k == -1 and not p.ignore_eos for p in options)
            return [
                SimpleNamespace(**item, finished=True, outputs=[SimpleNamespace(
                    text=text, token_ids=[3, b0.EOS], finish_reason="stop", stop_reason=None)])
                for item, text in zip(inputs, ("reason</think> Hello.</think>ok.<|im_end|>tail",
                                               "  Hello."), strict=True)
            ]

    monkeypatch.setattr(b0, "resolved_params",
                        lambda p: {k: v for k, v in vars(p).items() if k != "all_stop_token_ids"})
    rows = tiny[1]["SFT"]
    engine = Engine()
    with pytest.raises(ValueError, match="stop tokens"):
        prod.generate(rows, 1101, engine, Params)
    prod.fix_native_eos(engine)
    for seed in prod.passes("both"):
        cells = prod.score_batch("SFT", rows, seed, Checker, "EXPERIMENT", "example", engine, Params)
        prod.validate_batch(cells, "SFT", rows, seed, "EXPERIMENT", "example", Checker)
        assert cells[0]["response"] == "Hello.</think>ok."
        assert cells[0]["raw_response"].endswith("<|im_end|>tail")
        assert cells[0]["correct"] and cells[1]["instruction_correct"] == [False, True]
        assert cells[1]["correct"] is False
        assert cells[0]["seed"] == seed
        options = cells[0]["resolved_sampling"]
        assert (options["temperature"], options["top_p"]) == (
            (0.0, 1.0) if seed is None else (0.6, 0.95))
    engine.generate = lambda *args, **kwargs: []
    with pytest.raises(ValueError, match="incomplete"):
        prod.generate(rows, None, engine, Params)


@pytest.mark.parametrize("change", [
    {"key": 7}, {"mode": "greedy"}, {"seed": 1102}, {"seed": 1101.0},
    {"revision": "main"}, {"kind": "EXPERIMENT"}, {"timing_only": True},
    {"stage": "MathRL"}, {"campaign_id": "alien"}, {"raw_response": "other"},
    {"resolved_sampling": {**prod.sampling(1101, 32767), "top_p": 1.0}},
    {"instruction_correct": [False, False], "correct": True},
    {"truncated": True, "finish_reason": "length"}, {"response_token_ids": []},
])
def test_invalid_cells_fail_closed(tiny, change):
    rows = tiny[1]["IFRL"]
    cells = prod.score_batch("IFRL", rows, 1101, Checker, "SYNTHETIC", "test")
    cells[1].update(change)
    with pytest.raises(ValueError):
        prod.validate_batch(cells, "IFRL", rows, 1101, "SYNTHETIC", "test", Checker)


def test_valid_length_and_strict_replay(tiny):
    rows = [{**tiny[1]["IFRL"][0], "max_new_tokens": 2}]
    cells = prod.score_batch("IFRL", rows, 1101, Checker, "SYNTHETIC", "test")
    cells[0].update(truncated=True, finish_reason="length", response_token_ids=[5, 6])
    prod.validate_batch(cells, "IFRL", rows, 1101, "SYNTHETIC", "test", Checker)
    cells[0].update(instruction_correct=[False, False], correct=False)
    with pytest.raises(ValueError, match="replay"):
        prod.validate_batch(cells, "IFRL", rows, 1101, "SYNTHETIC", "test", Checker)


def test_interrupted_write_resume_and_invalid_workspaces(tiny, tmp_path, monkeypatch):
    work = tmp_path / "work"
    args = (work, tmp_path, tiny, ("SFT",), "both")
    original = os.replace

    def disk_full(src, dst):
        if dst.name.startswith("SFT-1102"):
            raise OSError("quota")
        original(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", disk_full)
        with pytest.raises(OSError, match="quota"):
            prod.run(*args, synthetic=True)
    committed = work / "SFT-1101-0000.json"
    assert committed.is_file() and not (work / "SFT-1102-0000.json").exists()
    before = committed.stat().st_mtime_ns
    resume = prod.run(*args, synthetic=True)
    assert resume["reused"] == 2 and resume["written"] == 16
    assert prod.run(*args, synthetic=True)["written"] == 0
    assert committed.stat().st_mtime_ns == before
    with pytest.raises(ValueError, match="Mixed campaign"):
        prod.run(*args)
    with pytest.raises(ValueError, match="Missing batch"):
        prod.export(work, tmp_path / "out", tiny, "SYNTHETIC", False)
    assert not (tmp_path / "out").exists()
    (work / "traces.jsonl").write_text("timing")
    with pytest.raises(ValueError, match="Foreign"):
        prod.run(*args, synthetic=True)
    (work / "traces.jsonl").unlink()
    payload = prod.read_file(committed)
    payload["cells"][0]["revision"] = "bad"
    committed.write_bytes(prod.canonical(payload).encode())
    with pytest.raises(ValueError, match="Corrupted"):
        prod.run(*args, synthetic=True)
    payload["sha256"] = prod.fingerprint(payload["cells"])
    committed.write_bytes(prod.canonical(payload).encode())
    with pytest.raises(ValueError, match="Mixed revision"):
        prod.run(*args, synthetic=True)
    tiny[0]["revision"] = "another"
    with pytest.raises(ValueError, match="Mixed campaign"):
        prod.run(*args, synthetic=True)


def test_another_run_cannot_supply_missing_cells(tiny, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    prod.run(a, tmp_path, tiny, ("SFT",), "both", synthetic=True)
    prod.run(b, tmp_path, tiny, ("SFT",), "sample", synthetic=True)
    (b / "SFT-greedy-0000.json").write_bytes((a / "SFT-greedy-0000.json").read_bytes())
    with pytest.raises(ValueError, match="contaminated"):
        prod.run(b, tmp_path, tiny, ("RLHF",), "both", synthetic=True)
    assert not list(b.glob("RLHF-*.json"))


@pytest.mark.skipif(not os.getenv("CASCADE_B0_SCORED_ASSETS"), reason="requires four pinned tokenizers")
def test_offline_dry_run_and_full_strict_campaign(tmp_path, monkeypatch, capsys):
    root = Path(os.environ["CASCADE_B0_SCORED_ASSETS"])
    eval_root = Path(os.getenv("CASCADE_EVAL_ASSETS", "artifacts/raw/eval"))
    monkeypatch.setattr(prod, "start_stage", lambda *_: pytest.fail("no inference in CPU tests"))
    monkeypatch.setattr(b0, "make_engine", lambda *_: pytest.fail("no model loads"))
    monkeypatch.setattr(assets, "urlopen", lambda *_: pytest.fail("no downloads"))
    monkeypatch.setattr(sys, "argv", ["b0_production", "--assets-dir", str(root),
                                      "--eval-assets", str(eval_root), "dry-run"])
    bundle = prod.load_assets(root, eval_root)
    monkeypatch.setattr(prod, "load_assets", lambda *_: bundle)
    prod.main()
    dry = json.loads(capsys.readouterr().out)
    assert dry["models_loaded"] == dry["jobs_submitted"] == 0
    assert dry["keys_sha256"] == "608f0f28c87981be16c3808d5aaf2660b784aebe71e20d038f0a9f9576e3d16f"
    assert dry["sample"] == 17312 and dry["greedy"] == 2164
    assert all(len(rows) == 541 for rows in bundle[1].values())
    for stage, rows in bundle[1].items():
        for row in rows:
            assert len(row["prompt_token_ids"]) + row["max_new_tokens"] == 32768
            assert row["rendered_prompt"].endswith(
                assets.SFT_SUFFIX if stage == "SFT" else " /no_think<|im_end|>\n<|im_start|>assistant\n")
    work, dest = tmp_path / "synthetic", tmp_path / "report"
    result = prod.run(work, root, bundle, prod.STAGES, "both", synthetic=True)
    assert result["written"] == 19476
    assert prod.run(work, root, bundle, prod.STAGES, "both", synthetic=True)["reused"] == 19476
    with pytest.raises(ValueError, match="Mixed campaign"):
        prod.export(work, dest, bundle, "EXPERIMENT", True)
    prod.export(work, dest, bundle, "SYNTHETIC", True)
    with pytest.raises(ValueError, match="unused"):
        prod.export(work, dest, bundle, "SYNTHETIC", True)
    manifest = prod.read_file(dest / "campaign.json")
    assert manifest["kind"] == "SYNTHETIC" and manifest["timing_only"] is False
    assert manifest["traces_sha256"] == b0.digest(dest / manifest["traces"])
    observed = set()
    with (dest / manifest["traces"]).open(encoding="utf-8") as stream:
        for line in stream:
            cell = json.loads(line)
            assert cell["kind"] == "SYNTHETIC" and cell["campaign_id"] == result["campaign_id"]
            assert cell["correct"] is all(cell["instruction_correct"])
            assert cell["raw_response"].endswith("<|im_end|>ignored")
            assert cell["mode"] == ("greedy" if cell["seed"] is None else "sample")
            observed.add((cell["stage"], cell["key"], cell["seed"]))
    assert observed == {(stage, row["key"], seed) for stage, rows in bundle[1].items()
                        for row in rows for seed in (*range(1101, 1109), None)}
    sample = tmp_path / "sample-only"
    prod.export(work, sample, bundle, "SYNTHETIC", False)
    assert prod.read_file(sample / "campaign.json")["counts"] == {"sample": 17312, "greedy": 0}
    with (sample / "traces.jsonl").open(encoding="utf-8") as stream:
        assert all(json.loads(line)["mode"] == "sample" for line in stream)
    separate = tmp_path / "greedy-private"
    report = tmp_path / "greedy-export"
    with pytest.raises(ValueError, match="isolated campaign"):
        prod.export(work, report, bundle, "SYNTHETIC", False, greedy_only=True)
    prod.run(separate, root, bundle, prod.STAGES[:3], "greedy", synthetic=True)
    with pytest.raises(ValueError, match="Missing batch"):
        prod.export(separate, report, bundle, "SYNTHETIC", False, greedy_only=True)
    result = prod.run(separate, root, bundle, prod.STAGES, "greedy", synthetic=True)
    assert result["reused"] == 1623 and result["written"] == 541
    result = prod.export(separate, report, bundle, "SYNTHETIC", False, greedy_only=True)
    assert result["counts"] == {"sample": 0, "greedy": 2164}
    with (report / "traces.jsonl").open(encoding="utf-8") as stream:
        assert all(json.loads(line)["mode"] == "greedy" for line in stream)
    if analysis := os.getenv("CASCADE_B0_ANALYSIS"):
        for output in (dest, sample):
            subprocess.run([sys.executable, "-m", "analysis", "--b0", str(output / "campaign.json"),
                            "--output", str(output / "consumer.json")], cwd=analysis, check=True)
            report = json.loads((output / "consumer.json").read_text(encoding="utf-8"))
            assert report["schema"] == "cascade-b0-report-1" and report["kind"] == "SYNTHETIC"
            assert report["sample"]["cells"] == 17312
            if output == sample:
                assert report["greedy"] is None
            else:
                assert report["greedy"]["cells"] == 2164
