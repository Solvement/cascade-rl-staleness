"""76564 mechanism check. No optimizer, generation, vLLM, or production output."""
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file

from cascade import train
from cascade.provenance import file_sha256, model_fingerprint, require_pinned_source
from cascade.train_ops import on_device, pack_tokens, token_logps, token_objective
from hpc.resume_probe import state_hash
from hpc.summarize import audit, read_rows

REPEATS = 3
SOURCE = Path("../v0-7a63719/runs/twins/Full-1")
OUT = Path("runs/backward-76564")
# Exact files from docs/g0/76564-observed.json. Check before deserializing RNG.
PINS = {
    "run.json": "800ad5b82c2410fb416b15967e28dcc27fd6b46ac59bc3b6a8322e790a3ecf0b",
    "before-rollout.json": "e905662d437342c89a2adaaa80ce5fe850f47a6be6823c6b7aa48c2ca588ff7f",
    "checkpoint-8.sha256": "219da5e6a90b9d549337b788086fc4e5f14b10092e01aef33005cb3f872abf8e",
    "requests-4.jsonl": "2c40aca46654408b689047c3b3216d345b349fc9336752d135384fd7a67c99cf",
    "metrics.jsonl": "914f55d3ef3fa1face8e830e8771e405bdd9ba80f3682f6c951e2940d2e31759",
    "reward_samples.jsonl": "61055ac8d47bd7ec504cf7458609bb0186bcbb8631f66e83b9209a6937ed7fea",
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def archive(root):
    for name, sha in PINS.items():
        need(file_sha256(root/name) == sha, name)
    lines = (root/"checkpoint-8.sha256").read_text().splitlines()
    c = root/"checkpoint-8"
    need(lines == [f"{file_sha256(f)}  {f.name}" for f in sorted(c.iterdir()) if f.is_file()],
         "checkpoint manifest")
    spec = json.loads((root/"run.json").read_bytes())
    wanted = dict(k=1, stage="S1", seed=100, domain="if", beta=0, repeat=False, batch=8,
                  microbatch=2, length=2048, warmup_steps=10, learning_rate=1e-5, full=False)
    need(all(spec[k] == v for k, v in wanted.items()), "wrong spec")
    return spec


def inputs(root, spec, tokenizer, data):
    metrics = read_rows(root/"metrics.jsonl")
    samples = read_rows(root/"reward_samples.jsonl")
    audit(metrics, 1, samples=samples)
    requests = read_rows(root/"requests-4.jsonl")
    step = samples[192:256]
    need(len(requests) == len(step) == 64 and metrics[3]["active_groups"] > 0, "step 4 coverage")
    records = [data[s["prompt_id"]] for s in step]
    prompts = tokenizer([r["prompt"] for r in records], add_special_tokens=False)["input_ids"]
    prompts = [ids[-spec["prompt_length"]:] for ids in prompts]
    completions = [r["token_ids"] for r in requests]
    decoded = tokenizer.batch_decode(completions, skip_special_tokens=True)
    rewards = train.reward_function("if")(decoded, [r["target"] for r in records])
    for i, (r, s, row) in enumerate(zip(requests, step, records, strict=True)):
        need(s["exposure_id"] == r["exposure_id"] == 192+i and r["request_seed"] == 100_000_492+i
             and r["prompt_sha256"] == state_hash(prompts[i]) and decoded[i] == s["completion"]
             and row["user_prompt"] == s["prompt"] and row["target"] == s["target"]
             and s["reward"] == rewards[i], f"invalid exposure {192+i}")
    values = torch.tensor(rewards, dtype=torch.float32).view(-1, 8)
    adv = ((values - values.mean(1, keepdim=True)) / (values.std(dim=1, keepdim=True)+1e-4)).flatten()
    lengths = list(map(len, completions))
    need(sum(lengths) == metrics[3]["dapo_tokens"], "token count")
    batches = []
    for i in range(0, 64, 2):
        b = pack_tokens(prompts[i:i+2], completions[i:i+2], tokenizer.pad_token_id)
        b.update(advantages=adv[i:i+2].repeat_interleave(torch.tensor(lengths[i:i+2])),
                 dapo_tokens=sum(lengths), reference=None, exposure_ids=[192+i, 193+i])
        batches.append(b)
    return batches


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if "cuda" in state:
        if isinstance(state["cuda"], list):
            torch.cuda.set_rng_state_all(state["cuda"])
        else:
            torch.cuda.set_rng_state(state["cuda"])
    return rng_hash(state)


def rng_hash(state):
    current = dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state())
    if "cuda" in state:
        current["cuda"] = (torch.cuda.get_rng_state_all() if isinstance(state["cuda"], list)
                           else torch.cuda.get_rng_state())
    return state_hash(current)


def gradient_report(grads):
    # Same unclipped reduction as the trainer, repeated on unmodified tensors.
    need(all(g is not None for g in grads.values()), "missing gradient")
    norms = [torch.nn.utils.get_total_norm(list(grads.values()), error_if_nonfinite=True).item()
             for _ in range(REPEATS)]
    hashes, squares = {}, []
    for name in sorted(grads):
        cpu = grads[name].detach().cpu()
        hashes[name] = state_hash(cpu)
        # Fixed parameter order, contiguous logical elements, read-only CPU FP64.
        a = cpu.contiguous().double().numpy().reshape(-1)
        squares.append(float(np.sum(np.square(a), dtype=np.float64)))
    return dict(by_parameter=hashes, gradient=state_hash(hashes),
                norms=norms, cpu_norm=math.sqrt(math.fsum(squares)))


def one(model, batch, params, observer=None):
    # Observe leaf gradients before addition to .grad and accumulated tensors after.
    incoming = {}

    def capture(name, grad):
        need(name not in incoming, "duplicate leaf hook")
        incoming[name] = grad.detach().clone()

    hooks = [p.register_hook(lambda g, n=name: capture(n, g)) for name, p in params.items()]
    try:
        current, entropy = (observer.forward(model, batch) if observer
                            else token_logps(model, batch, entropy=True))
        num, *_ = token_objective(current, batch["old"], batch["sampling"], batch["advantages"],
                                  batch["reference"], 0.2, 0.0)
        # CascadeTrainer._compute_loss and the Transformers accumulation division.
        loss = (num.sum() / batch["dapo_tokens"] * 32) / 32
        need(torch.isfinite(loss).item(), "nonfinite loss")
        loss.backward()
    finally:
        for hook in hooks:
            hook.remove()
    need(set(incoming) == set(params), "missing leaf gradient")
    extra = observer.observe(batch, current, num, loss, incoming, params) if observer else {}
    return dict(inputs=state_hash(batch), forward=state_hash([current, entropy]), **extra,
                loss=loss.item(), loss_hash=state_hash(loss),
                backward=gradient_report({k: incoming[k] for k in params}),
                accumulated=gradient_report({k: p.grad for k, p in params.items()}))


def differences(a, b):
    result = [key for key in ("rng_before", "inputs", "forward", "loss_hash", "rng_after")
              if a[key] != b[key]]
    for stage in ("backward", "accumulated"):
        left, right = a[stage], b[stage]
        for key in ("gradient", "cpu_norm", "norms"):
            if left[key] != right[key]:
                result.append(stage+"."+key)
        changed = [k for k, value in left["by_parameter"].items() if right["by_parameter"][k] != value]
        if changed:
            result.append(dict(stage=stage, count=len(changed), first=changed[0]))
    return result


def experiment(model, batches, rng, out, expected_policy, observer=None):
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    device = next(iter(params.values())).device
    buffers = {n: b.detach().clone() for n, b in model.named_buffers()}
    versions = {n: p._version for n, p in model.named_parameters()}
    frozen = dict(policy=expected_policy, buffers=state_hash(buffers),
                  training=state_hash({n: m.training for n, m in model.named_modules()}),
                  inputs=state_hash(batches), rng=state_hash(rng))
    active = next(i for i, b in enumerate(batches) if b["advantages"].ne(0).any())
    summary = dict(frozen=frozen, active=active, comparisons=[], runs=[], reduction_instability=[])
    for label, indices in (("single", [active]), ("ordered", range(len(batches)))):
        base = {}
        for rep in range(1, REPEATS+1):
            model.train()
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                for n, buf in model.named_buffers():
                    buf.copy_(buffers[n])
            # No mutable optimizer, no sampling. Assert every weight and reset all RNG.
            start = dict(policy=state_hash(model.state_dict()), buffers=state_hash(dict(model.named_buffers())),
                         training=state_hash({n: m.training for n, m in model.named_modules()}),
                         inputs=state_hash(batches), rng=restore_rng(rng))
            need(start == frozen and all(p.grad is None for p in params.values()), "nonidentical start")
            print("begin", label, rep, start, flush=True)
            rows = out/f"{label}-{rep}.jsonl"
            if observer:
                observer.begin(indices)
            with rows.open("x") as f:
                for i in indices:
                    before = rng_hash(rng)
                    result = one(model, on_device(batches[i], device), params, observer)
                    result.update(micro=i, rng_before=before, rng_after=rng_hash(rng))
                    f.write(json.dumps(result, sort_keys=True, allow_nan=False)+"\n")
                    f.flush()
                    if rep == 1:
                        base[i] = result
                    else:
                        diff = differences(base[i], result)
                        if diff:
                            summary["comparisons"].append(dict(condition=label, rep=rep, micro=i, changed=diff))
                    for key in ("backward", "accumulated"):
                        if len(set(result[key]["norms"])) != 1:
                            summary["reduction_instability"].append([label, rep, i, key])
            need(versions == {n: p._version for n, p in model.named_parameters()}
                 and state_hash(model.state_dict()) == expected_policy
                 and state_hash(dict(model.named_buffers())) == frozen["buffers"]
                 and state_hash(batches) == frozen["inputs"], "mutation")
            end = result["accumulated"]
            evidence = observer.finish() if observer else {}
            summary["runs"].append(dict(condition=label, rep=rep, count=len(indices), sha256=file_sha256(rows),
                                        initial=start, final_gradient=end["gradient"], **evidence,
                                        norm=end["norms"][0], cpu_norm=end["cpu_norm"]))
            print("end", label, rep, end["norms"], end["cpu_norm"], flush=True)
    return summary


def load_experiment():
    need(os.environ.get("SLURM_JOB_PARTITION") == "c12m85-a100-1" and torch.cuda.device_count() == 1
         and "A100" in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(), "single A100")
    spec = archive(SOURCE)
    base = Path(".cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots") / train.QWEN["revision"]
    fingerprint = model_fingerprint(base)
    require_pinned_source(base, fingerprint)
    need(spec["model_sha256"] == fingerprint, "wrong base")
    train.set_seed(100)
    tok = train.AutoTokenizer.from_pretrained(str(base), padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    data, sha = train.read_dataset(Path("data/if_train.jsonl"), tok, 8)
    need(spec["data_sha256"] == sha, "wrong data")
    batches = inputs(SOURCE, spec, tok, data)
    print("Verified step 4", len(batches), "microbatches", batches[0]["dapo_tokens"], "tokens", flush=True)
    device = torch.device("cuda:0")
    refs = train.reference_batches(tok, device, spec["prompt_length"])
    model, _ = train.load_policy(str(base), False, refs, device)
    checkpoint = SOURCE/"checkpoint-8"
    adapter = load_file(str(checkpoint/"adapter_model.safetensors"))
    set_peft_model_state_dict(model, adapter)
    prior = json.loads((SOURCE/"before-rollout.json").read_bytes())
    need(state_hash(get_peft_model_state_dict(model, save_embedding_layers=False))
         == state_hash(adapter) == prior["state"]["adapter"]["saved"], "adapter identity")
    rng = torch.load(checkpoint/"rng_state.pth", map_location="cpu", weights_only=False)
    need(all(state_hash(v) == prior["state"][k]["saved"] for k, v in rng.items()), "RNG identity")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    model.train()
    need(state_hash(model.state_dict()) == prior["policy"], "step 8 policy identity")
    restore_rng(rng)
    return model, batches, rng, prior["policy"]


def freeze_old(model, batches):
    device = next(model.parameters()).device
    with torch.no_grad():
        for b in batches:
            old, _ = token_logps(model, on_device(b, device))
            # Step 3 policy and original vLLM token logps are unavailable.
            # Unit IS correction is a fixed proxy, never a reconstructed trajectory.
            b.update(old=old.cpu(), sampling=old.cpu().clone())


def main():
    OUT.mkdir(exist_ok=False)
    model, batches, rng, policy = load_experiment()
    freeze_old(model, batches)
    result = experiment(model, batches, rng, OUT, policy)
    result.update(source_job="76564", weights_step=8, data_step=4, source_sha256=PINS,
                  job=os.environ["SLURM_JOB_ID"], device=torch.cuda.get_device_name(0), torch=torch.__version__,
                  attention=model.config._attn_implementation, train_dtype=str(next(p for p in model.parameters()
                                                                                  if p.requires_grad).dtype),
                  base_dtype=str(model.get_input_embeddings().weight.dtype), beta=0, epsilon=0.2,
                  scope="mechanism only; fixed old at 8, sampling=old; no vLLM, clipping, update or generation",
                  code_sha256=file_sha256(Path(__file__)), tokens=batches[0]["dapo_tokens"],
                  max_allocated=torch.cuda.max_memory_allocated(), max_reserved=torch.cuda.max_memory_reserved())
    with (OUT/"report.json").open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False)
    print("complete", file_sha256(OUT/"report.json"), "differences", len(result["comparisons"]), flush=True)


if __name__ == "__main__":
    main()
