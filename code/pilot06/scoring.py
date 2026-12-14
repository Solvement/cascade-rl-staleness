"""Offline, source-bound panel, dual KL, and non-training diagnostics."""
import json
from time import perf_counter
from types import SimpleNamespace

from cascade import continuity as c, evaluate, kl, kl_contract
from cascade.eval_assets import BENCHMARKS, read_jsonl
from cascade.eval_backend import VLLM, chat_tokens
from cascade.eval_contract import FROZEN
from cascade.ifeval_rescore import verify_evidence
from cascade.provenance import file_sha256
from .inputs import E456, require

FULL = tuple(BENCHMARKS)
CORE = ("ifeval", "math500")
DOMAINS = ("math", "if")


def model(root, b):
    return root/("merged" if b["s1_source_id"] else "base")


def adapter(root, b):
    if b["kind"] == "TIMING":
        return root/"smoke/I1-k1-s1/checkpoint-8"
    if b["stage"] == "I1":
        return root/f"runs/I1-k{b['k']}-s{b['seed']}/checkpoint-{b['step']}"
    return None


def panel_tasks(step):
    require(type(step) is int and step in range(0, 145, 16), "Off grid")
    return FULL if step in (0, 144) else CORE


def run_panel(root, dest, b):
    timing = b["kind"] == "TIMING"
    names = panel_tasks(b["step"])
    baseline = None if b["stage"] != "I1" else root/"eval/S1/000/summary.json"
    args = SimpleNamespace(model=model(root, b), adapter=adapter(root, b),
                           assets_dir=root/"assets", output_dir=dest/"panel",
                           limit=16 if timing else None, benchmarks=names, baseline_summary=baseline,
                           step=b["step"], chat_template=None, seed=42, batch_size=64,
                           max_new_tokens=2048, max_model_len=4096, gpu_memory_utilization=.85,
                           formal=False)
    result = evaluate.evaluate(args)
    require(result["model_id"] == b["model_id"] and result["adapter_id"] == b["adapter_id"]
            and result["ifeval_protocol_id"] == E456
            and all(result[k] == value for k, value in FROZEN["greedy"].items())
            and result["traces_sha256"] == file_sha256(args.output_dir/"traces.jsonl"),
            "Different model, adapter, scorer, generation settings or traces")
    counts = {n: [0, 0] for n in names}
    with (args.output_dir/"traces.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            pair = counts[row["benchmark"]]
            require(type(row["correct"]) is bool, "Missing verdict")
            pair[0] += 1
            pair[1] += row["correct"]
    for name in names:
        spec = FROZEN["benchmarks"][name]
        metric = result["metrics"][name]
        require([metric["n"], metric["correct"]] == counts[name]
                and metric["n"] == (16 if timing else spec["rows"])
                and metric["dataset_sha256"] == spec["sha256"], "Incomplete panel")
    if not timing:
        verify_evidence(result, E456)
    for name in ("traces.jsonl", "ifeval_protocol.json"):
        if (args.output_dir/name).exists():
            (args.output_dir/name).rename(dest/name)
    # Keep original trace bytes (including clean-process replay). The sidecar binds the run.
    result.update(decode_seed=result["seed"])
    result.update(b)
    result.update(panel_role="timing" if timing else "endpoint" if names == FULL else "cadence",
                  panel_scope="full" if names == FULL else "core", panel_complete=not timing and names == FULL,
                  pilot_complete=not timing, panel_contract_id=c.identity(FROZEN))
    c.publish(dest/"summary.json", result)


def build_bank(root, dest, b):
    timing = b["kind"] == "TIMING"
    args = SimpleNamespace(model=model(root, b), output_dir=dest/"samples", domains=DOMAINS,
                           if_holdout=root/"data/if_holdout.jsonl", math_holdout=root/"data/math_holdout.jsonl",
                           seed=42, max_new_tokens=2048, max_model_len=4096, batch_size=64,
                           gpu_memory_utilization=.85, chat_template=None, num_prompts=4 if timing else 256,
                           responses_per_prompt=4, formal=False)
    meta = kl.sample_reference(args)
    require(meta["model_id"] == b["model_id"], "Different bank policy")
    if not timing:
        meta["s1_source_id"] = b["s1_source_id"]
        meta["domain_banks"] = kl_contract.domain_banks(meta, read_jsonl(args.output_dir/"responses.jsonl"))
    # Keep the native non-mainline reference for the KL engine.
    c.publish(dest/"reference.json", {**meta, **b, "adapter_id": None, "sampling_seed": meta["seed"]})
    verify_bank(root, dest, b)


def verify_bank(root, dest, b):
    timing = b["kind"] == "TIMING"
    d = dest/"samples"
    raw = c.read(d/"reference.json")
    ref = c.read(dest/"reference.json")
    fields = dict(model=str(model(root, b)), model_id=b["model_id"], seed=42, max_model_len=4096,
                  num_prompts_per_domain=4 if timing else 256, responses_per_prompt=4, max_new_tokens=2048,
                  enable_thinking=False, temperature=1., top_p=1., top_k=-1, repetition_penalty=1.,
                  formal=False, chat_template=None, responses_sha256=file_sha256(d/"responses.jsonl"),
                  holdouts={n: str(root/f"data/{n}_holdout.jsonl") for n in DOMAINS})
    require(all(raw[k] == v for k, v in fields.items()) and ref["protocol_id"] == b["protocol_id"]
            and ref["s1_source_id"] == b["s1_source_id"] and ref["model_id"] == b["model_id"]
            and ref["responses_sha256"] == fields["responses_sha256"], "Wrong response bank")
    rows = read_jsonl(d/"responses.jsonl")
    require(raw["token_sha256"] == kl_contract.token_id(rows), "Corrupt bank")
    if not timing:
        # Reuse the frozen validation predicate, never publish a mainline formal bank.
        kl_contract.check_bank(dict(raw, formal=True, s1_source_id=b["s1_source_id"],
                                    domain_banks=ref["domain_banks"]), rows, b["model_id"])
    return ref


def run_kl(root, dest, b):
    timing = b["kind"] == "TIMING"
    bank = dest if timing else root/"bank"
    ref = verify_bank(root, bank, b)
    args = SimpleNamespace(reference_dir=bank/"samples", current_adapter=adapter(root, b),
                           output_dir=dest/"kl", domains=DOMAINS, step=b["step"], formal=False,
                           device="cuda", logit_chunk_size=128, if_savings=None)
    result = kl.score_checkpoint(args)
    require(result["adapter_id"] == b["adapter_id"], "Different KL adapter")
    kl_contract.require_domains(result["metrics"])
    for name, value in result["metrics"].items():
        require(value["n_responses"] == (16 if timing else 1024)
                and value["n_active_tokens"] > 0, "Incomplete KL")
        if not timing and not b["step"]:
            require(value["forward_kl_nats_sum"] == 0, "Nonzero S1 self-KL")
        value.update(domain=name, s1_source_id=b["s1_source_id"],
                     bank_id=None if timing else ref["domain_banks"][name]["bank_id"])
    result.update(b)
    result.update(scope="dual", traces_sha256=file_sha256(dest/"kl/traces.jsonl"),
                  bank_reference_sha256=file_sha256(bank/"reference.json"))
    c.publish(dest/"kl.json", result)


def gate(base, merged):
    for record, stage in ((base, "base"), (merged, "S1")):
        verify_evidence(record, E456)
        require(record["stage"] == stage and record["step"] == 0 and record["kind"] == "EXPERIMENT"
                and record["synthetic"] is False and record["panel_complete"] is True
                and record["protocol_id"] == base["protocol_id"] and set(record["metrics"]) == set(FULL),
                "Unmatched endpoint panel")
        for name, metric in record["metrics"].items():
            pin = FROZEN["benchmarks"][name]
            require(metric["n"] == pin["rows"] and metric["dataset_sha256"] == pin["sha256"]
                    and type(metric["correct"]) is int and 0 <= metric["correct"] <= metric["n"],
                    "Wrong gate counts")
    a, z = (x["metrics"]["ifeval"]["correct"] for x in (base, merged))
    return dict(passed=z-a >= 28, n=541, base_correct=a, s1_correct=z, gain_count=z-a, required_gain=28,
                base_summary_id=c.identity(base), s1_summary_id=c.identity(merged),
                protocol_id=merged["protocol_id"], s1_source_id=merged["s1_source_id"], ifeval_protocol_id=E456)


def timing_report(path, total):
    panel = c.read(path/"summary.json")
    ref, score = c.read(path/"reference.json"), c.read(path/"kl.json")
    result = dict(schema="pilot06-timing-v1", total_seconds=total,
                  eval_load_seconds=panel["startup_seconds"], tasks={})
    for key, metric in panel["metrics"].items():
        result["tasks"][key] = dict(n=metric["n"], full_n=FROZEN["benchmarks"][key]["rows"],
                                    seconds=metric["seconds"], tokens=metric["response_tokens"])
    for key, record in (("bank", ref), ("kl", score)):
        phases = record["timing"]
        result[key+"_load_seconds"] = phases["startup"]["seconds"]
        result[key] = {d: dict(n=16, full_n=1024, seconds=phases[d]["seconds"], tokens=phases[d]["active_tokens"])
                       for d in DOMAINS}
    return result


def probe(root, dest, b):
    from cascade.math_pool import order
    from cascade.rewards import score_math

    data = read_jsonl(root/"data/math_filtered.jsonl")
    indices = order(42)[:8]
    engine = VLLM(model(root, b), None, max_model_len=4096, gpu_memory_utilization=.85, seed=42)
    ids = [chat_tokens(engine.tokenizer, data[i]["prompt"])[-1024:] for i in indices for _ in range(8)]
    seeds = [42*1_000_003+j for j in range(64)]
    start = perf_counter()
    outputs = engine.generate(ids, max_tokens=2048, temperature=1., seeds=seeds)
    counts = [0]*8
    with (dest/"responses.jsonl").open("xb") as stream:
        for j, (result, seed) in enumerate(zip(outputs, seeds, strict=True)):
            group = j//8
            pid = indices[group]
            out, = result.outputs
            require(out.token_ids, "Empty probe")
            reward = int(score_math(out.text, data[pid]["target"]))
            counts[group] += reward
            stream.write(c.canonical(dict(group=group, prompt_id=pid, sample=j%8, request_seed=seed,
                                          response=out.text, reward=reward, finish_reason=out.finish_reason)) + b"\n")
    mixed = sum(0 < n < 8 for n in counts)
    c.publish(dest/"summary.json", dict(b, n=8, generations=8, group_passes=counts, active_groups=mixed,
                                       mixed_group_fraction=mixed/8, seconds=perf_counter()-start,
                                       responses_sha256=file_sha256(dest/"responses.jsonl")))
