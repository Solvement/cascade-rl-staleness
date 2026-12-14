"""CPU only. No operational mode accepts these synthetic fixtures."""
import tarfile
import time
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from cascade import continuity as c, ifeval_protocol as letters
from cascade.eval_contract import FROZEN
from cascade.provenance import file_sha256
from pilot06 import inputs, scoring, training, workflow as w
from pilot06.__main__ import parse


def args(cmd):
    return parse(["--root", "ignored", *cmd.split()])


def test_shapes_and_denials(tmp_path):
    for cmd in ("train --stage I1 --k 8 --seed 1", "train --stage S1 --seed 100",
                "evaluate --stage I1 --k 1 --seed 1 --step 0", "train --stage S1 --resume",
                "smoke --stage I1", "train --stage I1 --k 4 --seed 4", "freeze --pairs 1"):
        with pytest.raises(SystemExit):
            args(cmd)
    receipts = {}
    for label in ("S1", "I1-k1-s1", "I1-k4-s1", "eval"):
        pth = tmp_path/"smoke"/label
        pth.mkdir(parents=True)
        c.publish(pth/"terminal.json", {"synthetic": True})
        receipts[label] = file_sha256(pth/"terminal.json")
    p = w.design({}, 2, receipts, 123)
    assert p["seeds"] == [1, 2] and p["eval_steps"] == list(range(0, 145, 16))
    assert p["execution_order"] == ["I1-k4-s1", "I1-k1-s1", "I1-k4-s2", "I1-k1-s2"]
    (tmp_path/"evidence").mkdir()
    c.publish(tmp_path/"evidence/freeze.json", {"protocol_id": c.identity(p)})
    c.publish(tmp_path/"protocol.json", dict(p, protocol_id=c.identity(p)))
    with pytest.raises(ValueError, match="Seed"):
        w.cell(tmp_path, args("train --stage I1 --k 4 --seed 3"), {})
    with pytest.raises(ValueError, match="before freeze"):
        w.cell(tmp_path, args("smoke --stage S1"), {})
    (pth/"terminal.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Timing receipts"):
        w.protocol(tmp_path, {})
    assert scoring.panel_tasks(0) == scoring.panel_tasks(144) == scoring.FULL
    assert all(scoring.panel_tasks(i) == ("ifeval", "math500") for i in range(16, 144, 16))
    with pytest.raises(ValueError):
        scoring.panel_tasks(8)


def fake_panel(stage, count):
    return dict(stage=stage, step=0, kind="EXPERIMENT", synthetic=False, panel_complete=True,
                traces_sha256="0"*64, protocol_id="a"*64, s1_source_id="b"*64,
                ifeval_protocol_id=inputs.E456, ifeval_replay=dict(schema="ifeval-replay-e440-v1",
                    ifeval_protocol_id=inputs.E456, prompts=541, instructions=834, traces_sha256="0"*64),
                metrics={n: dict(correct=count if n == "ifeval" else 1, n=p["rows"], dataset_sha256=p["sha256"])
                         for n, p in FROZEN["benchmarks"].items()})


def test_gate():
    a, b = fake_panel("base", 121), fake_panel("S1", 148)
    assert not scoring.gate(a, b)["passed"]
    b["metrics"]["ifeval"]["correct"] += 1
    assert scoring.gate(a, b)["passed"]
    for bad in (dict(b, kind="TIMING"), dict(b, synthetic=True), dict(b, ifeval_protocol_id="f"*64),
                dict(b, ifeval_replay={}), dict(b, protocol_id="a"*63)):
        with pytest.raises(ValueError):
            scoring.gate(a, bad)


def test_timing_schema(tmp_path):
    panel = {name: dict(n=16, seconds=0.5, response_tokens=20) for name in scoring.FULL}
    c.publish(tmp_path/"summary.json", dict(metrics=panel, startup_seconds=20))
    phases = {"startup": {"seconds": 10}, "math": {"seconds": 4, "active_tokens": 10},
              "if": {"seconds": 3, "active_tokens": 20}}
    for n in ("reference", "kl"):
        c.publish(tmp_path/f"{n}.json", dict(timing=phases))
    t = scoring.timing_report(tmp_path, 100)
    assert t["total_seconds"] == 100 and t["bank_load_seconds"] == t["kl_load_seconds"] == 10
    assert t["bank"]["math"] == dict(n=16, full_n=1024, seconds=4, tokens=10)
    assert t["kl"]["if"] == dict(n=16, full_n=1024, seconds=3, tokens=20)
    assert t["tasks"]["ifeval"] == dict(n=16, full_n=541, seconds=.5, tokens=20)


def test_nonzero_after_return_and_no_second_attempt(tmp_path, monkeypatch):
    task = args("smoke --stage S1")
    monkeypatch.setattr(w, "run_process", lambda *a: -6)
    with pytest.raises(RuntimeError, match="exited -6"):
        w.dispatch(tmp_path, task, {}, -1)
    path = tmp_path/"smoke/S1"
    term = c.read(path/"terminal.json")
    assert term["status"] == "unresolved" and term["returncode"] == -6
    with pytest.raises(ValueError):
        w.complete(path, w.smoke_id({}))
    with pytest.raises(ValueError, match="already exists"):
        w.dispatch(tmp_path, task, {}, -1)


def test_private_archive(tmp_path):
    root = tmp_path/"test"
    path = root/"runs/S1/checkpoint-8"
    path.mkdir(parents=True)
    for n in ("checkpoint.json", "adapter_model.safetensors", "optimizer.pt"):
        (path/n).write_bytes(b"test")
    (root/"data").mkdir()
    (root/"data/private.json").write_bytes(b"private")
    for include in (True, False):
        f = tmp_path/f"test{include}.tgz"
        assert w.archive(root, f, include)["sha256"] == file_sha256(f)
        with tarfile.open(f) as bundle:
            assert len(bundle.getnames()) == (3 if include else 1)
            assert all(s.startswith("runs/S1/") for s in bundle.getnames())
        with pytest.raises(FileExistsError):
            w.archive(root, f, include)


def test_probe(monkeypatch, tmp_path):
    class Engine:
        def __init__(self, *args, **kwargs):
            self.tokenizer = None

        def generate(self, ids, **kw):
            assert len(ids) == len(set(kw["seeds"])) == 64
            return [SimpleNamespace(outputs=[SimpleNamespace(
                text=r"\boxed{1}" if i%8 < i//8 else r"\boxed{0}", finish_reason="stop", token_ids=[1])])
                for i in range(64)]
    monkeypatch.setattr(scoring, "VLLM", Engine)
    monkeypatch.setattr(scoring, "chat_tokens", lambda *a: [1, 2])
    monkeypatch.setattr(scoring, "read_jsonl", lambda *a: [dict(prompt="x", target="1")]*1922)
    scoring.probe(tmp_path, tmp_path, dict(kind="DIAGNOSTIC", seed=42, s1_source_id="fake"))
    result = c.read(tmp_path/"summary.json")
    assert result["group_passes"] == list(range(8))
    assert result["mixed_group_fraction"] == 7/8


def test_private_pins_if_present():
    private = inputs.ROOT/"artifacts/raw"
    folder = private/"screening"
    if not folder.exists():
        pytest.skip("Requires original private screening and evaluation inputs")
    inputs.validate(private/"e0-v2-data", inputs.SPLITS)
    assert inputs.check_pool(folder)["eligible_count"] == 1922
    value = inputs.panel(private/"eval")
    assert [d["letter"] for d in value["draws"]] == ["t", "v"]
    # Compare non-platform bytes to the real archived Linux receipt.
    ref = c.read(private/"base/ifeval_protocol.json")
    assert letters.identity(ref) == inputs.E456
    for k in ("python", "system", "machine"):
        ref.pop(k)
        value.pop(k)
    assert value == ref


def smoke_receipts(tmp_path):
    (tmp_path/".pilot06.lock").touch()
    key = w.smoke_id({})
    for label in ("S1", "I1-k1-s1", "I1-k4-s1", "eval"):
        path = tmp_path/"smoke"/label
        path.mkdir(parents=True)
        ev = tmp_path/"evidence"/"smoke"/label
        ev.mkdir(parents=True)
        reg = dict(attempt_id=label, path=path.relative_to(tmp_path).as_posix(), binding=dict(protocol_id=key))
        digest = c.publish(ev/"registration.json", reg)
        c.publish(path/"terminal.json", dict(kind="TIMING", status="complete", returncode=0,
                                            protocol_id=key, registration_id=digest,
                                            evidence=inputs.files(ev), files={}, attempt_id=label))
    return ev, path, key


def test_freeze_and_verify_external_evidence(tmp_path):
    ev, path, key = smoke_receipts(tmp_path)
    plan = w.freeze(tmp_path, {}, 3)
    assert w.protocol(tmp_path, {}) == plan
    assert plan["execution_order"][-2:] == ["I1-k4-s3", "I1-k1-s3"]
    with pytest.raises(FileExistsError):
        w.freeze(tmp_path, {}, 2)
    c.publish(ev/"second-process.json", {})
    with pytest.raises(ValueError, match="independent evidence"):
        w.complete(path, key)


def test_full_compatibility_and_schedule_cli():
    assert args("freeze --pairs 2").schedule == args("freeze --pairs 3 --schedule full").schedule == "full"
    assert args("freeze --pairs 2 --schedule sparse").schedule == "sparse"
    for cmd in ("freeze --pairs 3 --schedule sparse", "freeze --pairs 2 --schedule fake",
                "train --stage S1 --schedule sparse"):
        with pytest.raises(SystemExit):
            args(cmd)
    for n, old in [(2, "72206c510fce0870b8454f8b2febefaab8aec698defe418ca4662e73f38c9312"),
                   (3, "7aab4a625ec343bd983f5a35e6ebd9529775bd11dbd9691e8c9b1ba7bd9fdb5d")]:
        original = w.design({}, n, {}, 123, "full")
        assert "schedule" not in original and c.identity(original) == old
    for pairs in (True, 2.0, 3):
        with pytest.raises(ValueError):
            w.design({}, pairs, {}, 123, "sparse")


def test_sparse_bound_at_freeze_and_in_child(tmp_path, monkeypatch):
    smoke_receipts(tmp_path)
    p = w.freeze(tmp_path, {}, 2, "sparse")
    assert p["schedule"] == "sparse" and p["eval_steps"] == [0, 16, 144]
    assert p["steps"] == 144 and p["save_steps"] == 8 and p["seeds"] == [1, 2]
    assert p["protocol_id"] == c.identity({k: v for k, v in p.items() if k != "protocol_id"})
    assert p["execution_order"] == ["I1-k4-s1", "I1-k1-s1", "I1-k4-s2", "I1-k1-s2"]
    with pytest.raises(FileExistsError):
        w.freeze(tmp_path, {}, 2, "full")
    with pytest.raises(ValueError, match="outside frozen"):
        w.cell(tmp_path, args("evaluate --stage I1 --k 1 --seed 1 --step 32"), {})
    monkeypatch.setattr(w, "inspected", lambda _: {})
    c.publish(tmp_path/"inputs.json", {})
    b = dict(inputs.EXPERIMENT, protocol_id=p["protocol_id"], stage="I1", seed=1, k=4)
    for s in (16, 144):
        w.verify_phase(tmp_path, f"eval/I1-k4-s1/{s:03}", dict(b, step=s), ["panel", "kl"])
    for s in (0, 8, 16.0, 32, 128):
        with pytest.raises(ValueError, match="outside frozen"):
            w.verify_phase(tmp_path, "eval/I1-k4-s1/016", dict(b, step=s), ["panel", "kl"])
    with pytest.raises(ValueError):
        w.verify_phase(tmp_path, "eval/I1-k4-s1/016", dict(b, step=16), ["panel"])
    with pytest.raises(ValueError):
        w.verify_phase(tmp_path, "eval/I1-k4-s1/032", dict(b, stage="S1", step=32), ["panel", "kl"])
    with pytest.raises(ValueError):
        w.verify_phase(tmp_path, "runs/I1-k4-s3", dict(b, seed=3), ["train"])
    # Even a different self-consistent full plan cannot replace the local freeze.
    full = w.design({}, 2, p["smoke"], p["frozen_at_ns"])
    for wrong in (full, dict(full, schedule="full"), dict(full, eval_steps=[0, 16, 144]),
                  dict(full, schedule="sparse"), dict(p, seeds=[True, 2]), dict(p, eval_steps=[0, 16., 144])):
        changed = {k: v for k, v in wrong.items() if k != "protocol_id"}
        for key in (p["protocol_id"], c.identity(changed)):
            (tmp_path/"protocol.json").write_bytes(c.canonical(dict(changed, protocol_id=key)) + b"\n")
            with pytest.raises(ValueError):
                w.protocol(tmp_path, {})


@pytest.mark.parametrize("schedule,grid", [("sparse", [16, 144]), ("full", list(range(16, 145, 16)))])
def test_formal_dispatch_grid_and_previous_cell(tmp_path, monkeypatch, schedule, grid):
    smoke_receipts(tmp_path)
    plan = w.freeze(tmp_path, {}, 2, schedule)
    s1 = dict(model_id="a"*64, s1_source_id="b"*64, attempt_id="s1")
    monkeypatch.setattr(w, "source", lambda *_: s1)
    monkeypatch.setattr(w, "require_gate", lambda *_: None)
    visited = []

    def completed(path, key, **kw):
        assert key == plan["protocol_id"]
        if path.parent.name == "I1-k4-s1":
            visited.append(int(path.name))
            return dict(s1, step=int(path.name))
        if path.parent.name == "runs":
            assert all("\\" not in f for f in kw["selected"])
            return dict(s1, verified_steps=144, k=4, seed=1, stage="I1", attempt_id="arm")
        return s1

    monkeypatch.setattr(w, "complete", completed)
    for label, phases in (("base", ["panel"]), ("S1", ["panel", "kl"])):
        path, b, selected = w.cell(tmp_path, args("evaluate --stage "+label), {})
        assert path.name == "000" and selected == phases and scoring.panel_tasks(b["step"]) == scoring.FULL
    for step in grid:
        folder = tmp_path/f"runs/I1-k4-s1/checkpoint-{step}"
        folder.mkdir(parents=True)
        (folder/"adapter_config.json").write_bytes(b"{}")
        (folder/"adapter_model.safetensors").write_bytes(b"synthetic")
        c.publish(folder/"checkpoint.json", dict(model_id=s1["model_id"], attempt_id="arm",
                                                 adapter_id=w.adapter_id(folder), step=step))
        a = args(f"evaluate --stage I1 --k 4 --seed 1 --step {step}")
        path, b, phases = w.cell(tmp_path, a, {})
        assert path.name == f"{step:03}" and b["attempt_id"] == "arm" and phases == ["panel", "kl"]
        assert scoring.panel_tasks(step) == (scoring.FULL if step == 144 else scoring.CORE)
    _, b, phases = w.cell(tmp_path, args("train --stage I1 --k 1 --seed 1"), {})
    assert visited == grid and phases == ["train"]
    assert training.recipe(b)["steps"] == 144 and training.recipe(b)["vllm_memory"] == .30


def test_device_allowlist(monkeypatch):
    import torch

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("NVIDIA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(torch.version, "cuda", "12.4")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: label)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=size))
    assert inputs.GPU_GIB["NVIDIA RTX A5000"] == inputs.GPU_GIB["NVIDIA GeForce RTX 3090"] == (22, 24)
    for label, (lo, hi) in inputs.GPU_GIB.items():
        for size in (lo*2**30, hi*2**30):
            assert inputs.gpu() == dict(name=label, bytes=size, cuda="12.4")
        for size in (lo*2**30-1, hi*2**30+1, float(hi*2**30), True):
            with pytest.raises(ValueError):
                inputs.gpu()
    size = 24*2**30
    for label in ("RTX A5000", "NVIDIA RTX A5000 Laptop GPU", "NVIDIA GeForce RTX 3090 Ti",
                  "NVIDIA GeForce RTX 3090 MIG", "NVIDIA RTX 4090", "NVIDIA A40"):
        with pytest.raises(ValueError):
            inputs.gpu()
    label = "NVIDIA RTX A5000"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-fixture")
    with pytest.raises(ValueError):
        inputs.gpu()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(ValueError):
        inputs.gpu()


def test_independent_ifeval_replay_cpu(tmp_path, monkeypatch):
    assets = inputs.ROOT/"artifacts/raw/eval"
    if not assets.is_dir():
        pytest.skip("Requires the local frozen evaluation assets")
    from cascade import evaluate
    from cascade.provenance import model_fingerprint
    dest = tmp_path/"eval"
    dest.mkdir()
    native = evaluate.evaluate

    def local_panel(a):
        a.assets_dir = assets
        return native(a)

    monkeypatch.setattr(evaluate, "evaluate", local_panel)
    key = letters.identity(inputs.panel(assets))
    monkeypatch.setattr(scoring, "E456", key)
    full = all(find_spec(name) for name in ("emoji", "syllapy", "pkg_resources"))
    if not full:  # The repository's CPU training venv lacks IFBench dependencies.
        monkeypatch.setattr(scoring, "panel_tasks", lambda _: ("ifeval",))

    class Synthetic:
        def __init__(self, *args, **kwargs):
            self.tokenizer = None

        def generate(self, ids, **kwargs):
            return [SimpleNamespace(outputs=[SimpleNamespace(text="test" if not full else "", token_ids=[1],
                                     stop_reason=None, finish_reason="stop")]) for _ in ids]

    monkeypatch.setattr(evaluate, "VLLM", Synthetic)
    monkeypatch.setattr(evaluate, "chat_tokens", lambda *a: [1, 2])
    tiny(tmp_path/"base")
    b = dict(kind="SYNTHETIC", step=0, stage="base", synthetic=True, adapter_id=None,
             model_id=c.identity(model_fingerprint(tmp_path/"base")), s1_source_id=None)
    scoring.run_panel(tmp_path, dest, b)
    report = c.read(dest/"summary.json")
    assert report["ifeval_replay"]["instructions"] == 834
    assert report["metrics"]["ifeval"]["n"] == 541
    assert report["traces_sha256"] == file_sha256(dest/"traces.jsonl")
    assert sum(m["n"] for m in report["metrics"].values()) == (2960 if full else 541)


def tiny(path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, **{str(i): i for i in range(3, 64)}}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                        eos_token="[EOS]", padding_side="left",
                                        chat_template="{{ messages[0].content }} {{ ' 42' if not enable_thinking else ' 43' }}")
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                             head_dim=8, eos_token_id=2, pad_token_id=1, tie_word_embeddings=True,
                             use_cache=False))
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return tokenizer


def test_bank_and_self_kl(tmp_path, monkeypatch):
    import torch
    from cascade import kl
    from cascade.provenance import model_fingerprint
    from cascade.eval_kl import TransformersPolicy

    data = inputs.ROOT/"artifacts/raw/e0-v2-data"
    if not data.exists():
        pytest.skip("Requires the frozen holdouts")
    torch.set_num_threads(1)
    inputs.import_files(data, tmp_path/"data", {
        k: h for k, h in inputs.SPLITS.items() if k.endswith("_holdout.jsonl")})
    tok = tiny(tmp_path/"merged")

    class Synthetic:
        def __init__(self, *args, **kw):
            self.tokenizer = tok
            self.offset = 0

        def generate(self, ids, **kw):
            length = 1 if self.offset < 256 else 2
            self.offset += len(ids)
            return [SimpleNamespace(outputs=[SimpleNamespace(
                text="test", token_ids=[3]*length, finish_reason="stop",
                stop_reason=None, index=i) for i in range(kw["n"])]) for _ in ids]

    monkeypatch.setattr(kl, "VLLM", Synthetic)
    monkeypatch.setattr(kl, "chat_tokens", lambda *a: [8, 9])
    monkeypatch.setattr("cascade.eval_kl.TransformersPolicy",
                        lambda model, device, adapter: TransformersPolicy(model, "cpu", adapter))
    b = dict(kind="SYNTHETIC", stage="S1", model_id=c.identity(model_fingerprint(tmp_path/"merged")),
             s1_source_id="a"*64, protocol_id="d"*64, adapter_id=None, step=0, synthetic=True, seed=100)
    bank, dest = tmp_path/"bank", tmp_path/"eval"
    scoring.build_bank(tmp_path, bank, b)
    scoring.run_kl(tmp_path, dest, b)
    result = c.read(dest/"kl.json")
    m, f = (result["metrics"][name] for name in ("math", "if"))
    assert m["n_active_tokens"] == 1024 and f["n_active_tokens"] == 2048
    assert m["bank_id"] != f["bank_id"]
    assert m["forward_kl_nats_sum"] == f["forward_kl_nats_sum"] == 0.
    with pytest.raises(ValueError):
        scoring.verify_bank(tmp_path, bank, dict(b, s1_source_id="f"*64))
    with (bank/"samples/responses.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError):
        scoring.verify_bank(tmp_path, bank, b)


@pytest.mark.parametrize("stage,k", [("S1", 1), ("I1", 4)])
def test_cpu_steps_and_merge(tmp_path, stage, k, monkeypatch):
    """Real TRL trainer/updates, PEFT and checkpoint writer, with synthetic engine tokens only."""
    import torch
    from cascade import train
    from cascade.provenance import content_id, model_fingerprint, execution
    from cascade.train_ops import Sample
    from datasets import Dataset
    from trl import GRPOConfig

    torch.set_num_threads(1)
    train.set_seed(100)
    src, evidence, path = tmp_path/"base", tmp_path/"evidence", tmp_path/"out"
    evidence.mkdir()
    path.mkdir()
    tok = tiny(src)
    b = dict(inputs.TIMING, stage=stage, k=k, seed=100 if stage == "S1" else 1, attempt_id="fixture",
             protocol_id="0"*64, s1_source_id=None, model_id=content_id(model_fingerprint(src)))
    cell = training.recipe(b)
    reg = dict(attempt_id="fixture", cell=cell, cell_id=c.identity(cell))
    process = dict(attempt_id="fixture", pid=1, started_ns=time.time_ns())
    journal = c.Journal(evidence, path, reg, process)
    spec = dict(cell, cell_id=reg["cell_id"], resume=None)
    if stage == "I1":
        spec.update(math_pool=inputs.math_pool.descriptor())
    c.publish(path/"run.json", spec)
    c.publish(evidence/"registration.json", reg)
    c.publish(evidence/"process.json", process)

    class CPU(train.CascadeTrainer):
        def _sample_rollout(self, prompts):
            return [Sample([3+j%8], [-4.1], False) for j in range(len(prompts))], .1, {}

    cfg = GRPOConfig(output_dir=str(path), use_cpu=True, use_vllm=False, gradient_checkpointing=False,
                     per_device_train_batch_size=2, gradient_accumulation_steps=32,
                     steps_per_generation=32*k, num_generations=8, num_iterations=1,
                     max_steps=8, beta=0., seed=cell["seed"], max_prompt_length=16, max_completion_length=8,
                     scale_rewards=True, loss_type="dapo", lr_scheduler_type="constant_with_warmup",
                     warmup_steps=10, learning_rate=1e-5, logging_steps=1, save_steps=8,
                     remove_unused_columns=False, report_to=[], disable_tqdm=True,
                     dataloader_pin_memory=False, disable_dropout=True)
    model, probe = train.load_policy(str(src), False, train.reference_batches(tok, "cpu", 16), "cpu", torch.float32)

    def reward(completions, **_):
        return [float(i%2) for i in range(len(completions))]

    rows = [dict(prompt="4 5", user_prompt="4", prompt_id=i, target="1") for i in range(1922)]
    trainer = CPU(model=model, reference_probe=probe, args=cfg, reward_funcs=reward,
                  train_dataset=Dataset.from_list(rows), processing_class=tok, run_spec=spec, journal=journal)
    with execution(path, spec, 8, None):
        trainer.train()
        journal.finish()
    check, start = training.attempt(evidence, process, path)
    assert check == cell
    metrics, samples, _ = training.verify_chain(path, evidence, cell, start, complete=True)
    assert len(metrics) == 8 and len(samples) == 512 and metrics[-1]["active_groups"] == 8
    assert metrics[-1]["reference_post_update_verified"]
    cpu_summary = training.summarize

    def with_telemetry(rows, *a, **kw):
        # Allocator counters have no CPU equivalent. No substitution in the CLI.
        return cpu_summary([dict(r, peak_memory_bytes=0, peak_reserved_memory_bytes=0)
                            for r in rows], *a, **kw)

    monkeypatch.setattr(training, "summarize", with_telemetry)
    assert training.finalize(path, evidence, b, 0)["verified_steps"] == 8
    assert c.read(path/"timing.json")["mixed_group_fraction"] == 1.
    report = training.merge_reload(src, path/"checkpoint-8", tmp_path/"reloaded", "cpu")
    assert report["examples"] == 8 and report["merged_to_reload_max_abs"] <= .001
    with (path/"metrics.jsonl").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError):
        training.verify_chain(path, evidence, cell, start, complete=True)
