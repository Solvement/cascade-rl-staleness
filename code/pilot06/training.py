"""The original GRPO update, sampler, reference probe, checkpoint writer and V0 cleanup."""
import json
from types import SimpleNamespace

from cascade import continuity as c, lag_metrics, math_pool
from cascade.pilot_evidence import first_collapse
from cascade.provenance import adapter_id, execution, file_sha256, model_fingerprint
from hpc.summarize import audit, summarize

from .inputs import BASE_ID, POOL, SPLITS, require

SPEC = dict(repeat=False, batch=8, microbatch=2, length=2048, prompt_length=1024,
            beta=0., full=False, learning_rate=1e-5, vllm_memory=.30, save_steps=8)


def recipe(binding):
    math = binding["stage"] == "I1"
    return dict(binding, **SPEC, steps=8 if binding["kind"] == "TIMING" else 144 if math else 96,
                domain="math" if math else "if", stage1_id=binding["model_id"],
                data_sha256=POOL["math_filtered.jsonl"] if math else SPLITS["if_train.jsonl"])


def train(root, path, evidence, binding):
    from cascade import train as engine
    from transformers import AutoTokenizer, set_seed

    reg, process = c.read(evidence/"registration.json"), c.read(evidence/"process.json")
    cell = recipe(binding)
    require(cell == reg["cell"] and process["attempt_id"] == binding["attempt_id"], "Wrong training cell")
    journal = c.Journal(evidence, path, reg, process)
    src = root/("merged" if binding["s1_source_id"] else "base")
    fingerprint = model_fingerprint(src)
    require(c.identity(fingerprint) == cell["model_id"], "Changed starting model")
    args = SimpleNamespace(**cell, output=path)
    config = engine.trainer_config(args)
    device = config.device
    require(device.type == "cuda", "Expected CUDA")
    engine.configure_vllm()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(src, padding_side="left", local_files_only=True)
    data = root/"data"/("math_filtered.jsonl" if cell["domain"] == "math" else "if_train.jsonl")
    dataset, sha = engine.read_dataset(data, tokenizer, args.batch*args.k)
    require(sha == cell["data_sha256"], "Changed training input")
    spec = dict(cell, cell_id=reg["cell_id"], model_sha256=fingerprint, rollout_engine="vllm-v0",
                sleep_level=1, is_cap=engine.IS_CAP, warmup_steps=config.warmup_steps, resume=None,
                reference_model_id=cell["model_id"])
    if cell["domain"] == "math":
        spec["math_pool"] = math_pool.descriptor()
    c.publish(path/"run.json", spec)
    with execution(path, spec, args.steps, None):
        engine.train_policy(args, tokenizer, device, config, str(src), dataset,
                            engine.reward_function(args.domain), spec, None, journal)
        rows = list(map(json.loads, (path/"metrics.jsonl").read_bytes().splitlines()))
        c.publish(path/"lag_metrics.json", lag_metrics.by_lag(rows))
        journal.finish()


def attempt(reg, process, run):
    start = c.read(reg/"start.json")
    registration = c.read(reg/"registration.json")
    spec = c.read(run/"run.json")
    a, cell = registration["attempt_id"], registration["cell"]
    state = start["initial"]
    require(registration["cell_id"] == c.identity(cell) == spec["cell_id"]
            and all(spec[k] == v for k, v in cell.items()) and spec["resume"] is None
            and start["process"] == process and process["attempt_id"] == a == spec["attempt_id"]
            and start["registration_id"] == c.identity(registration)
            and start["run_sha256"] == file_sha256(run/"run.json")
            and state["resume"] is None and state["model_id"] == spec["model_id"]
            and state["cursor"] == state["step"] == state["scheduler_epoch"] == state["optimizer_entries"] == 0,
            "Inconsistent initial state")
    return cell, c.identity(start)


def verify_chain(run, evidence, cell, previous, *, complete):
    """Rebuild the side journal from exact metric, reward and checkpoint bytes."""
    a, k = cell["attempt_id"], cell["k"]
    metrics = (run/"metrics.jsonl").read_bytes().splitlines(keepends=True)
    rewards = (run/"reward_samples.jsonl").read_bytes().splitlines(keepends=True)
    n = len(metrics)
    require(0 < n <= cell["steps"] and len(rewards) >= n*64, "Incomplete reward prefix")
    if complete:
        require(n == cell["steps"] and len(rewards) == n*64
                and len(list(evidence.glob("step-*.json"))) == n
                and {p.name for p in run.glob("checkpoint-*")} ==
                {f"checkpoint-{s}" for s in range(8, n+1, 8)}, "Extra/missing steps")
    rows = list(map(json.loads, metrics))
    samples = list(map(json.loads, rewards[:n*64]))
    expected = math_pool.order(cell["seed"]) if cell["domain"] == "math" else None
    for step, raw in enumerate(metrics, 1):
        i = step-1
        r = rows[i]
        first = i*64
        ck = None
        if step % 8 == 0:
            folder = run/f"checkpoint-{step}"
            ck = c.checkpoint_hash(folder, a, step)
            record = c.read(folder/"checkpoint.json")
            require(record["model_id"] == cell["model_id"] and record["adapter_id"] == adapter_id(folder)
                    and c.read(folder/"trainer_state.json")["global_step"] == step, "Checkpoint mismatch")
        link = c.link(a, previous, step, raw, rewards[first:first+64], ck, False)
        require(link == c.read(evidence/f"step-{step:03}.json"), "Broken evidence chain")
        previous = c.identity(link)
        block = samples[first:first+64]
        require(all(s["group_id"] == i*8+j//8 and s["prompt_id"] == r["groups"][j//8]["prompt_id"]
                    and s["rollout"] == i//k+1 and s["step"] == i-i%k+1 and s["sample"] == i%k*64+j
                    and s["reward"] in (0, 1) for j, s in enumerate(block))
                and r["reward_sum"] == sum(s["reward"] for s in block)
                and r["generation_policy_step"] == i-i%k and r["policy_lag"] == i%k
                and all(r[x] == cell[x] for x in ("stage", "k", "seed", "model_id"))
                and r["active_groups"] == sum(0 < sum(s["reward"] for s in block[j:j+8]) < 8
                                               for j in range(0, 64, 8)), "Wave or reward mismatch")
        if expected is not None:
            require([g["prompt_id"] for g in r["groups"]] == math_pool.prompts(expected, i),
                    "Unpaired math prompts")
    if complete:
        end = c.read(evidence/"end.json")
        require((end["steps"], end["last"], end["attempt_id"]) == (n, previous, a), "Incomplete chain")
        audit(rows, k, samples=samples)
    return rows, samples, previous


def finalize(run, evidence, binding, rc):
    process = c.read(evidence/"process.json")
    cell, initial = attempt(evidence, process, run)
    require(recipe(binding) == cell, "Different training conditions")
    rows, samples, head = verify_chain(run, evidence, cell, initial, complete=rc == 0)
    collapse = first_collapse(rows)
    if rc:
        return {"first_collapse": collapse, "verified_steps": len(rows)}
    event = c.read(run/"execution.json")
    events = list(map(json.loads, (run/"events.jsonl").read_bytes().splitlines()))
    require(len(events) == 2 and event == events[1] and event["status"] == "complete"
            and events[0] == dict({k: v for k, v in event.items() if k != "ended_ns"}, status="incomplete")
            and event["attempt_id"] == binding["attempt_id"] and event["resume"] is None
            and event["steps"] == len(rows) and event["adapter_root"] == str(run.resolve())
            and process["pid"] > 0 and process["started_ns"] <= event["started_ns"]
            <= c.read(evidence/"end.json")["ended_ns"] <= event["ended_ns"],
            "Incomplete execution or reentry")
    stats = summarize(rows, cell["k"], samples=samples)
    stats.update(steps=len(rows), step_seconds=[r["step_elapsed_seconds"] for r in rows],
                 mixed_group_fraction=stats["active_groups"]/(len(rows)*8),
                 first_collapse=collapse, journal_head=head)
    c.publish(run/"timing.json", dict(binding, **stats))
    return dict(first_collapse=collapse, verified_steps=len(rows), journal_head=head)


def merge_reload(source, checkpoint, dest, device):
    """Same eight BF16 token probes as cascade.merge, without a fictitious Slurm receipt."""
    import gc
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from cascade.train import reference_batches
    from cascade.train_ops import token_logps
    from pathlib import Path

    recorded = PeftConfig.from_pretrained(str(checkpoint), local_files_only=True).base_model_name_or_path
    require(recorded and Path(recorded).resolve() == source.resolve(), "Wrong adapter base")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    batches = reference_batches(tokenizer, device, 1024)

    def load(p):
        return AutoModelForCausalLM.from_pretrained(
            p, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def values(model):
        result = torch.cat([token_logps(model, b)[0].cpu() for b in batches])
        require(torch.isfinite(result).all(), "Nonfinite merge probe")
        return result

    policy = PeftModel.from_pretrained(load(source), str(checkpoint), local_files_only=True).eval()
    before = values(policy)
    with policy.disable_adapter():
        base = values(policy)
    merged = policy.merge_and_unload(safe_merge=True).eval()
    fused = values(merged)
    merged.save_pretrained(dest, safe_serialization=True)
    tokenizer.save_pretrained(dest)
    del merged, policy
    gc.collect()
    restored = load(dest)
    after, again = values(restored), values(restored)
    torch.testing.assert_close(fused, after, atol=0.001, rtol=0)
    torch.testing.assert_close(after, again, atol=0.001, rtol=0)
    return dict(examples=len(batches), tokens=before.numel(), dtype="bfloat16",
                premerge_to_reload_max_abs=(before-after).abs().max().item(),
                premerge_to_reload_mean_abs=(before-after).abs().mean().item(),
                base_to_reload_max_abs=(base-after).abs().max().item(),
                merged_to_reload_max_abs=(fused-after).abs().max().item(),
                repeat_max_abs=(after-again).abs().max().item())


def origin(root, model_id):
    run = root/"runs/S1"
    term = c.read(run/"terminal.json")
    checkpoint = run/"checkpoint-96"
    return dict(model_id=model_id, base_model_id=BASE_ID, protocol_id=term["protocol_id"],
                attempt_id=term["attempt_id"], terminal_sha256=file_sha256(run/"terminal.json"),
                checkpoint_sha256=c.checkpoint_hash(checkpoint, term["attempt_id"], 96))


def merge(root, dest, binding):
    src = root/"base"
    ck = root/"runs/S1/checkpoint-96"
    start = origin(root, None)
    require(c.identity(model_fingerprint(src)) == BASE_ID, "Wrong source")
    report = merge_reload(src, ck, dest, "cuda")
    fp = model_fingerprint(dest)
    model_id = c.identity(fp)
    require(model_id != BASE_ID and report["examples"] == 8, "Merge identity failure")
    original = origin(root, model_id)
    require(original == dict(start, model_id=model_id), "Training evidence changed")
    c.publish(dest/"merge.json", dict(binding, **report, model_id=model_id, model_sha256=fp,
                                      adapter_id=adapter_id(ck), s1_source=original,
                                      s1_source_id=c.identity(original)))
