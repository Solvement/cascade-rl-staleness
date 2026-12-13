import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, TrainerCallback, set_seed
from trl import GRPOConfig

from cascade import train_ops
from cascade.train import (
    CascadeTrainer,
    latest_checkpoint,
    load_policy,
    model_fingerprint,
    parse_args,
    read_dataset,
    reference_batches,
)
from cascade.train_ops import Sample, pack_tokens, token_logps, token_objective


@pytest.mark.parametrize("seed", [42, 100, 0, 101])
def test_external_launcher_explicit_engine_seed(monkeypatch, seed):
    engine_args = {}
    sleeps = []
    pins = []
    monkeypatch.setattr("cascade.v0_cleanup.pin_callbacks", lambda: pins.append(True))

    def capture(**kwargs):
        assert pins == [True]
        engine_args.update(kwargs)
        return SimpleNamespace(sleep=lambda level: sleeps.append(level))

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=capture))
    trainer = SimpleNamespace(
        args=SimpleNamespace(seed=seed, vllm_gpu_memory_utilization=0.30,
                             per_device_train_batch_size=2),
        max_prompt_length=1024, max_completion_length=2048, accumulation=32,
    )
    CascadeTrainer._make_vllm(trainer, "local-policy")
    assert engine_args["distributed_executor_backend"] == "external_launcher"
    assert type(engine_args["seed"]) is int and engine_args["seed"] == seed
    assert engine_args["tensor_parallel_size"] == 1 and engine_args["enable_sleep_mode"]
    assert sleeps == [1]


def tokenizer():
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, **{str(i): i for i in range(3, 64)}}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]", padding_side="left",
        chat_template="{{ messages[0].content }} {{ ' 42' if not enable_thinking else ' 43' }}",
    )


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def standalone(tmp_path_factory):
    path = tmp_path_factory.mktemp("s1")
    set_seed(123)
    config = Qwen3Config(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, eos_token_id=2, pad_token_id=1, use_cache=False,
    )
    policy = get_peft_model(
        Qwen3ForCausalLM(config), LoraConfig(r=2, lora_alpha=4, target_modules="all-linear", task_type="CAUSAL_LM")
    )
    with torch.no_grad():
        for name, weight in policy.named_parameters():
            if "lora_B" in name:
                weight.fill_(0.01)
    policy.merge_and_unload().save_pretrained(path)
    tokenizer().save_pretrained(path)
    return path


def direct_logps(model, batch):
    mask = batch["completion_mask"]
    ids, attention = batch["input_ids"], batch["attention_mask"]
    width = mask.shape[1]
    logits = model(
        input_ids=ids,
        attention_mask=attention,
        position_ids=(attention.cumsum(1) - 1).clamp_min(0),
        use_cache=False,
    ).logits[:, -width - 1 : -1]
    return logits.float().log_softmax(-1)[mask].gather(1, ids[:, -width:][mask][:, None]).flatten()


class TinyCPUTrainer(CascadeTrainer):
    """Real GRPO training and CPU sampling with a controlled engine distribution shift."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace = []
        self.generated = []
        self.microtrace = []
        self.saved_generation_logps = {}

    @torch.no_grad()
    def _sample_rollout(self, prompt_ids):
        step = self.state.global_step
        self.generated.append((step, len(prompt_ids)))
        samples = []
        for index, prompt in enumerate(prompt_ids):
            generator = torch.Generator().manual_seed(self._request_seed(index))
            length = 1 + index % 3
            exact, ids, sampled = [], [], []
            for _ in range(length):
                logits = self.model(
                    input_ids=torch.tensor([prompt + ids]), use_cache=False
                ).logits[0, -1].float()
                shifted = logits + torch.linspace(-0.45, 0.45, len(logits))
                distribution = shifted.log_softmax(-1)
                token = int(torch.multinomial(distribution.exp(), 1, generator=generator))
                ids.append(token)
                exact.append(logits.log_softmax(-1)[token].item())
                sampled.append(distribution[token].item())
            self.saved_generation_logps[self._request_seed(index)] = exact
            samples.append(Sample(ids, sampled, length == 3))
        return samples, 1.0, {}

    def _score_rollout(self, inputs):
        rollout = super()._score_rollout(inputs)
        for batch in rollout["microbatches"]:
            expected = [
                logp
                for index in batch["exposure_ids"]
                for logp in self.saved_generation_logps[self.args.seed * 1_000_003 + index]
            ]
            torch.testing.assert_close(batch["old"], torch.tensor(expected), atol=2e-6, rtol=0)
        return rollout

    def _compute_loss(self, model, batch):
        loss = super()._compute_loss(model, batch)
        with torch.no_grad():
            current = direct_logps(model, batch)
            old, sampler, ref, advantages = (
                batch["old"], batch["sampling"], batch["reference"], batch["advantages"]
            )
            policy_ratio = (current - old).exp()
            sampler_ratio = (old - sampler).exp().clamp(max=3)
            kl = ((ref - current).exp() - 1 - (ref - current)) * policy_ratio if self.beta else 0
            numerator = (
                -torch.minimum(policy_ratio * advantages, policy_ratio.clamp(0.8, 1.2) * advantages)
                * sampler_ratio + self.beta * kl
            ).sum().item()
            assert loss.item() == pytest.approx(numerator * self.accumulation / batch["dapo_tokens"], abs=2e-6)
            self.microtrace.append({
                "prompt_ids": batch["prompt_ids"],
                "exposure_ids": batch["exposure_ids"],
                "lengths": batch["completion_mask"].sum(1).tolist(),
                "old_logps": old.tolist(),
                "sampling_logps": sampler.tolist(),
                "current_logps": current.tolist(),
                "reference_logps": ref.tolist() if ref is not None else None,
                "engine_is": sampler_ratio.tolist(),
                "policy_ratio": policy_ratio.tolist(),
                "dapo_numerator": numerator,
                "dapo_denominator": batch["dapo_tokens"],
            })
        return loss

    def log(self, logs, start_time=None):
        super().log(logs, start_time)
        if "loss" in logs:
            row = self.state.log_history[-1]
            record = {key: value for key, value in row.items() if not (
                "seconds" in key or "per_second" in key or "memory" in key
            )}
            record["microbatches"] = self.microtrace
            self.trace.append(record)
            self.microtrace = []


def make_trainer(output, standalone, *, k=1, repeat=False, steps=16, micro=2, warmup=10, cls=TinyCPUTrainer,
                 seed=42, lr=0.02, beta=0.05):
    set_seed(seed)
    processing = tokenizer()
    device = torch.device("cpu")
    model, probe = load_policy(str(standalone), False, reference_batches(processing, device, 16), device, torch.float32)
    # An incomplete final optimizer group exercises identical dropped epoch tails.
    dataset = Dataset.from_list([
        {"prompt": f"{i} 44" if i % 2 else str(i), "user_prompt": str(i), "target": "1", "prompt_id": i}
        for i in range(3, 20)
    ])
    accumulation = 16 // micro
    args = GRPOConfig(
        output_dir=str(output), use_cpu=True, use_vllm=False, gradient_checkpointing=False,
        per_device_train_batch_size=micro, gradient_accumulation_steps=accumulation,
        steps_per_generation=accumulation if repeat else k * accumulation,
        num_generations=8, num_iterations=k if repeat else 1, max_steps=steps, beta=beta, seed=seed,
        max_prompt_length=16, max_completion_length=3, scale_rewards=True, loss_type="dapo",
        lr_scheduler_type="constant_with_warmup", warmup_steps=warmup, learning_rate=lr,
        logging_steps=1, save_steps=8, remove_unused_columns=False, report_to=[], disable_tqdm=True,
        dataloader_pin_memory=False, disable_dropout=True,
    )

    def reward(completions, target, **_):
        return [float(index % 8 >= 4) for index, _ in enumerate(zip(completions, target, strict=True))]

    return cls(
        model=model, reference_probe=probe, args=args, reward_funcs=reward, train_dataset=dataset,
        processing_class=processing, run_spec={"k": k, "repeat": repeat, "micro": micro,
                                            "seed": seed, "learning_rate": lr, "beta": beta},
    )


def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("boundary", [False, True])
def test_twin_probes_use_96_step_schedule_and_restore_from_eight(tmp_path, standalone, boundary, monkeypatch):
    from hpc.resume_probe import ProbeTrainer, state_hash
    import shutil
    import random
    import numpy as np

    def mock_engine(trainer, ids):
        trainer.record_request_seeds(list(range(100000812, 100000876)))
        return [SimpleNamespace(token_ids=[1, 2], truncated=False) for _ in ids], 1., {}

    monkeypatch.setattr(CascadeTrainer, "_sample_rollout", mock_engine)

    class Twin(TinyCPUTrainer, ProbeTrainer):
        def _sample_rollout(self, prompt_ids):
            if self.state.global_step == 8:
                def cursor():
                    return state_hash((self._step, self.state.global_step, self.state.epoch, prompt_ids,
                                       torch.get_rng_state(), random.getstate(), np.random.get_state()))
                before = cursor()
                ProbeTrainer._sample_rollout(self, prompt_ids * 4)
                assert cursor() == before
                path = Path(self.args.output_dir)
                self.pre = json.loads((path/"before-rollout.json").read_bytes())
                assert self.pre["policy"] == state_hash(self.model.state_dict())
                assert len(load_rows(path/"requests-9.jsonl")) == 64
            return super()._sample_rollout(prompt_ids)

    def fixture(path):
        trainer = make_trainer(path, standalone, seed=100, steps=16, cls=Twin, beta=0.)
        trainer.run_spec["stage"] = "S1"
        if not boundary:
            # Like the production IF dataset, keep step 9 within the same epoch.
            trainer.train_dataset = trainer.train_dataset.select(list(range(17)) * 2)
        return trainer

    full = fixture(tmp_path/"first")
    full.train()
    dst = tmp_path/"second"
    shutil.copytree(tmp_path/"first"/"checkpoint-8", dst/"checkpoint-8")
    for file in (full.metrics_path, full.reward_samples_path):
        shutil.copyfile(file, dst/file.name)
    other = fixture(dst)
    other.train(resume_from_checkpoint=str(dst/"checkpoint-8"))
    assert full.state.max_steps == other.state.max_steps == 96
    assert full.state.global_step == other.state.global_step == 16
    assert full.pre == other.pre
    assert load_rows(full.reward_samples_path) == load_rows(other.reward_samples_path)
    differences = {k for k, pair in full.pre["state"].items() if pair["loaded"] != pair["saved"]}
    # Starting a new DataLoader epoch advances CPU RNG on both paths.
    assert differences == ({"cpu"} if boundary else set())


def rows_for_step(step, field):
    return [value for micro in step["microbatches"] for value in micro[field]]


class Interrupt(TrainerCallback):
    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            control.should_save = True
            control.should_training_stop = True


@pytest.fixture(scope="module")
def waves(tmp_path_factory, standalone):
    root = tmp_path_factory.mktemp("waves")
    runs = {}
    for name, k, repeat in (("k1", 1, False), ("k8", 8, False), ("repeat", 8, True)):
        trainer = make_trainer(root / name, standalone, k=k, repeat=repeat)
        frozen = {name: val.clone() for name, val in trainer.model.state_dict().items() if ".lora_" not in name}
        trainer.train()
        for key, val in frozen.items():
            torch.testing.assert_close(trainer.model.state_dict()[key], val, rtol=0, atol=0)
        runs[name] = trainer
    return runs


def test_two_wave_traces(waves):
    k1, k8, repeat = (waves[key] for key in ("k1", "k8", "repeat"))
    assert k1.generated == [(step, 16) for step in range(16)]
    assert k8.generated == [(0, 128), (8, 128)]
    assert repeat.generated == [(0, 16), (8, 16)]
    lr = [step["learning_rate"] for step in k1.trace]
    assert lr == pytest.approx([min(step / 10, 1) * 0.02 for step in range(16)])
    assert [row["learning_rate"] for row in k8.trace] == [row["learning_rate"] for row in repeat.trace] == lr
    assert [step["policy_lag"] for step in k1.trace] == [0] * 16
    for arm in (k1, k8, repeat):
        for step in arm.trace:
            assert step["clip_count"] == step["clip_upper_count"] + step["clip_lower_count"]
            assert step["clip_fraction"] == pytest.approx(step["clip_count"] / step["active_tokens"])
            assert step["is_cap_fraction"] == pytest.approx(step["is_cap_count"] / step["active_tokens"])
            assert step["reward_count"] == 16
            if arm == k1:
                assert step["ratio_upper_count"] == step["ratio_lower_count"] == 0
    for stale in (k8, repeat):
        assert [step["policy_lag"] for step in stale.trace] == list(range(8)) * 2
        assert stale.trace[15]["policy_abs_logp_gap"] > 0.01
        assert abs(stale.trace[15]["ppo_ratio_mean"] - 1) > 1e-4
    for step1, step8 in zip(k1.trace, k8.trace, strict=True):
        assert rows_for_step(step1, "prompt_ids") == rows_for_step(step8, "prompt_ids")
        assert rows_for_step(step1, "exposure_ids") == rows_for_step(step8, "exposure_ids")
        assert len(set(rows_for_step(step8, "prompt_ids"))) == 2
    assert rows_for_step(k8.trace[0], "exposure_ids") == list(range(16))
    assert rows_for_step(repeat.trace[0], "exposure_ids") == rows_for_step(repeat.trace[7], "exposure_ids")
    assert rows_for_step(repeat.trace[8], "old_logps") == rows_for_step(repeat.trace[15], "old_logps")

    for name, trainer in waves.items():
        assert len(trainer.trace) == 16
        audit = load_rows(trainer.reward_samples_path)
        assert len(audit) == sum(count for _, count in trainer.generated)
        by_id = {row["exposure_id"]: row for row in audit}
        assert len(by_id) == len(audit)
        for step in trainer.trace:
            micros = step["microbatches"]
            total = sum(rows_for_step(step, "lengths"))
            assert all(micro["dapo_denominator"] == total for micro in micros)
            assert step["dapo_loss"] == pytest.approx(sum(micro["dapo_numerator"] for micro in micros) / total, abs=2e-6)
            assert step["active_groups"] == 2 and step["prompt_groups"] == 2
            consumed = [by_id[exposure_id] for exposure_id in rows_for_step(step, "exposure_ids")]
            assert step["reward_sum"] == sum(row["reward"] for row in consumed)
            assert step["reward_count"] == len(consumed) == 16
            assert [row["prompt_id"] for row in consumed] == rows_for_step(step, "prompt_ids")
            for index, group in enumerate(step["groups"]):
                responses = consumed[index * 8 : (index + 1) * 8]
                assert [row["exposure_id"] for row in responses] == group["exposure_ids"]
                assert all(row["group_id"] == group["group_id"] and row["prompt_id"] == group["prompt_id"]
                           for row in responses)
            assert step["kl"] == pytest.approx(step["kl_sum"] / step["active_tokens"], abs=2e-6)
            if step["policy_lag"] == 0:
                assert step["policy_abs_logp_gap"] < 2e-6
                assert step["sampling_abs_logp_gap"] > 0.05
        assert trainer.trace[-1]["reference_post_update_verified"]
        assert trainer.trace[-1]["reference_post_update_max_abs"] <= 0.001
        target = os.environ.get("CASCADE_TRACE_DIR")
        if target:
            file = Path(target) / f"trace-{name}.jsonl"
            file.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in trainer.trace), encoding="utf-8")


@pytest.mark.parametrize(("mode", "k", "repeat"), [("k1", 1, False), ("k8", 8, False), ("repeat", 8, True)])
def test_exact_mid_wave_resume(tmp_path, standalone, waves, mode, k, repeat):
    before = make_trainer(tmp_path, standalone, k=k, repeat=repeat)
    before.add_callback(Interrupt(11))
    before.train()
    checkpoint = latest_checkpoint(tmp_path)
    (tmp_path / "checkpoint-99").mkdir()
    assert latest_checkpoint(tmp_path) == checkpoint
    for file in (before.metrics_path, before.reward_samples_path):
        with file.open("a", encoding="utf-8") as stream:
            stream.write('{"step": 99}\n{"torn":')
    after = make_trainer(tmp_path, standalone, k=k, repeat=repeat)
    after.train(resume_from_checkpoint=str(checkpoint))
    control = waves[mode]
    assert before.generated + after.generated == control.generated
    for observed, expected in zip(before.trace + after.trace, control.trace, strict=True):
        assert observed["microbatches"] == expected["microbatches"]
        for key in ("step", "learning_rate", "policy_lag", "reuse", "dapo_tokens", "loss", "dapo_loss"):
            assert observed[key] == expected[key]
    for key, value in control.model.state_dict().items():
        torch.testing.assert_close(after.model.state_dict()[key], value, rtol=0, atol=0)
    assert load_rows(after.reward_samples_path) == load_rows(control.reward_samples_path)


def test_first_minibatch_unaffected_by_other_seven(tmp_path, standalone):
    gradients = []
    losses = []
    records = []
    for index, k in enumerate((1, 1, 8, 8)):
        trainer = make_trainer(tmp_path / str(index), standalone, k=k, steps=k)
        trainer.state.max_steps = k
        inputs = [
            trainer.train_dataset[(group + (index if group >= 2 else 0)) % len(trainer.train_dataset)]
            for group in range(2 * k) for _ in range(8)
        ]
        reference_batches_for_step = []
        for _ in range(trainer.accumulation):
            batch = trainer._prepare_inputs(inputs)
            reference_batches_for_step.append(batch)
            trainer._compute_loss(trainer.model, batch).div(trainer.accumulation).backward()
        actual = {name: param.grad.clone() for name, param in trainer.model.named_parameters() if param.requires_grad}
        trainer.model.zero_grad()
        terms = []
        for batch in reference_batches_for_step:
            current = direct_logps(trainer.model, batch)
            old, sampler, ref, adv = (batch[key] for key in ("old", "sampling", "reference", "advantages"))
            rho = torch.exp(current - old)
            correction = torch.exp(old - sampler).clamp(max=3)
            delta = ref - current
            terms.append(-torch.minimum(rho * adv, rho.clamp(0.8, 1.2) * adv) * correction
                         + trainer.beta * rho * (torch.exp(delta) - 1 - delta))
        direct = torch.cat(terms).mean()
        direct.backward()
        assert direct.item() == pytest.approx(trainer._step_sums[-2].item() / batch["dapo_tokens"], abs=1e-6)
        differences = []
        for name, param in trainer.model.named_parameters():
            if param.requires_grad:
                torch.testing.assert_close(actual[name], param.grad, atol=2e-7, rtol=0)
                differences.append((actual[name] - param.grad).abs().max().item())
        gradients.append(actual)
        losses.append(direct.detach())
        records.append({
            "case": ("k1", "k1-repeat", "k8-altered-tail-a", "k8-altered-tail-b")[index],
            "completion_lengths": [length for item in reference_batches_for_step for length in
                                   item["completion_mask"].sum(1).tolist()],
            "first_update_tokens": batch["dapo_tokens"],
            "direct_loss": direct.item(),
            "trainer_loss": trainer._step_sums[-2].item() / batch["dapo_tokens"],
            "max_abs_gradient": max(value.abs().max().item() for value in actual.values()),
            "max_abs_gradient_error_vs_direct": max(differences),
            "max_abs_gradient_error_vs_k1": max(
                (value - gradients[0][name]).abs().max().item() for name, value in actual.items()
            ),
        })
    assert any(value.abs().max() > 1e-6 for value in gradients[0].values())
    for run, loss in zip(gradients[1:], losses[1:], strict=True):
        torch.testing.assert_close(loss, losses[0], rtol=0, atol=0)
        for name in run:
            torch.testing.assert_close(run[name], gradients[0][name], rtol=0, atol=0)
    target = os.environ.get("CASCADE_TRACE_DIR")
    if target:
        (Path(target) / "trace-dapo.jsonl").write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in records), encoding="utf-8"
        )


def test_partial_wave_internal_rollout_only_samples_remaining_groups(tmp_path, standalone):
    trainer = make_trainer(tmp_path, standalone, k=8, steps=10)
    trainer.train()
    assert trainer.generated == [(0, 128), (8, 32)]
    assert len(load_rows(trainer.reward_samples_path)) == 160


def test_vllm_sync_does_not_modify_frozen_bf16_weights(tmp_path, standalone):
    trainer = make_trainer(tmp_path, standalone, steps=1)
    model = trainer.model.to(torch.bfloat16)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.fill_(0.13)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    merged = {}
    driver = SimpleNamespace(model_runner=SimpleNamespace(model=SimpleNamespace(load_weights=merged.update)))
    executor = SimpleNamespace(driver_worker=driver)
    trainer.llm = SimpleNamespace(
        llm_engine=SimpleNamespace(model_executor=executor), reset_prefix_cache=lambda: None
    )
    trainer._move_model_to_vllm()
    assert all("lora_" not in name and ".base_layer." not in name for name in merged)
    layer = model.get_base_model().get_submodule("model.layers.0.self_attn.q_proj")
    weight = layer.base_layer.weight
    torch.testing.assert_close(
        merged["model.layers.0.self_attn.q_proj.weight"],
        (weight + layer.get_delta_weight(model.active_adapter)).to(weight.dtype),
    )
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)


def test_vllm_adapter_keeps_sampling_logps_and_sleeps_at_level_one(tmp_path, standalone, monkeypatch):
    trainer = make_trainer(tmp_path, standalone, k=8)
    calls = []
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (35, 40))
    monkeypatch.setattr(trainer, "_move_model_to_vllm", lambda: calls.append("sync"))

    def generate(requests, *, sampling_params, use_tqdm):
        calls.append("generate")
        assert requests == [{"prompt_token_ids": [5]}, {"prompt_token_ids": [6]}]
        for index, params in enumerate(sampling_params):
            assert params.seed == 42_000_126 + index
            assert (params.temperature, params.top_p, params.top_k, params.repetition_penalty) == (1, 1, -1, 1)
            assert params.logprobs == 1 and params.stop_token_ids == [2]
        item = SimpleNamespace(token_ids=[7], logprobs=[{7: SimpleNamespace(logprob=-0.5)}], finish_reason="length")
        return [SimpleNamespace(outputs=[item])] * 2

    trainer.llm = SimpleNamespace(
        wake_up=lambda tags: calls.extend(tags), sleep=lambda level: calls.append(level), generate=generate
    )
    samples, _, memory = CascadeTrainer._sample_rollout(trainer, [[5], [6]])
    assert samples == [Sample([7], [-0.5], True)] * 2
    assert calls == ["weights", "sync", "kv_cache", "generate", 1]
    assert memory["after_sleep"] == 5


def test_no_partial_waves_and_standalone_only(tmp_path, standalone):
    cli = ["--data", "test.jsonl", "--domain", "math", "--output", "run"]
    assert parse_args(cli + ["--k", "8", "--steps", "16"]).save_steps == 8
    for stage in ("P1", "I1", "I2", "R"):
        with pytest.raises(SystemExit):
            parse_args(cli + ["--stage", stage])
    with pytest.raises(SystemExit):
        parse_args(cli + ["--k", "8", "--steps", "10"])
    with pytest.raises(SystemExit):
        parse_args(cli + ["--k", "8", "--steps", "16", "--save-steps", "10"])
    assert "model.safetensors" in model_fingerprint(standalone)
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="standalone merged"):
        model_fingerprint(tmp_path)
    path = tmp_path / "data.jsonl"
    path.write_text('{"prompt":"4","target":"7"}\n', encoding="utf-8")
    dataset, _ = read_dataset(path, tokenizer(), 1)
    assert dataset[0] == {"prompt": "4  42", "user_prompt": "4", "target": "7", "prompt_id": 0}


def test_correction_and_bias_corrected_kl_have_separate_ratios():
    current = torch.tensor([-1.3, -0.8], requires_grad=True)
    old = torch.tensor([-1.3, -1.4])
    sampling = torch.tensor([-1.5, -3.0])
    reference = torch.tensor([-1.2, -1.0])
    advantage = torch.tensor([-1.0, 1.0])
    loss, correction, ratio, clipped, kl = token_objective(current, old, sampling, advantage, reference, 0.2, 0.05)
    torch.testing.assert_close(correction, torch.tensor([1.22140276, 3.0]))
    assert ratio[0] == 1 and ratio[1] > 1.2
    assert clipped.tolist() == [False, True]
    delta = reference - current
    torch.testing.assert_close(kl, (delta.exp() - 1 - delta) * ratio)
    loss.sum().backward()
    assert current.grad.abs().min() > 0


def test_chunked_logprobs_match_dense_reference(standalone, monkeypatch):
    monkeypatch.setattr(train_ops, "LOGIT_CHUNK", 2)
    model = Qwen3ForCausalLM.from_pretrained(standalone)
    batch = pack_tokens([[3, 4, 5], [6]], [[7, 8], [9]], 1)
    dense = direct_logps(model, batch)
    selected, entropy = token_logps(model, batch, entropy=True)
    torch.testing.assert_close(selected, dense, atol=1e-6, rtol=0)
    assert entropy.shape == dense.shape and entropy.min() > 0


def test_if8_exact_checkpoint_extension_and_seed_drift(tmp_path, standalone):
    options = dict(seed=100, lr=1e-5, beta=0.0)
    run = tmp_path / "gate"
    before = make_trainer(run, standalone, steps=8, **options)
    before.train()
    checkpoint = latest_checkpoint(run)
    assert checkpoint.name == "checkpoint-8"
    for member in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json",
                   "adapter_model.safetensors", "cascade_rollout.pt", "checkpoint.json"):
        assert (checkpoint / member).is_file(), member
    state = json.loads((checkpoint / "trainer_state.json").read_bytes())
    assert state["save_steps"] == state["global_step"] == 8
    with pytest.raises(ValueError, match="original data"):
        make_trainer(run, standalone, steps=12, seed=101, lr=1e-5, beta=0.0).train(
            resume_from_checkpoint=str(checkpoint))
    for file in (before.metrics_path, before.reward_samples_path):
        with file.open("a") as f:
            f.write('{"step":9}\n{"broken":')
    after = make_trainer(run, standalone, steps=12, **options)
    after.train(resume_from_checkpoint=str(checkpoint))
    full = make_trainer(tmp_path / "full", standalone, steps=12, **options)
    full.train()
    assert before.generated + after.generated == full.generated
    assert load_rows(after.reward_samples_path) == load_rows(full.reward_samples_path)
    for observed, expected in zip(before.trace + after.trace, full.trace, strict=True):
        assert observed["learning_rate"] == expected["learning_rate"]
        assert observed["microbatches"] == expected["microbatches"]
    for key, value in full.model.state_dict().items():
        torch.testing.assert_close(after.model.state_dict()[key], value, rtol=0, atol=0)
