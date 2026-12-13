"""Read-only checks of immutable S1 training artifacts. Never a merge or promotion path."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from cascade.provenance import (checkpoint_record, content_id, file_sha256, model_fingerprint,
                                require_pinned_source)
from hpc.summarize import audit, read_rows


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def verify_manifest(root, manifest):
    need(not root.is_symlink() and all(p.is_file() and not p.is_symlink() for p in root.iterdir()),
         "Unexpected or indirect checkpoint entry")
    lines = manifest.read_text().splitlines()
    expected = {p.resolve(): file_sha256(p) for p in root.iterdir() if p.is_file()}
    seen = {}
    for line in lines:
        sha, name = line.split("  ", 1)
        seen[Path(name).resolve()] = sha
    need(len(lines) == len(expected) and seen == expected, "Changed or incomplete checkpoint manifest")
    return file_sha256(manifest)


def inspect(run, sealed, base, job):
    spec = read(run / "run.json")
    event = read(run / "execution.json")
    wanted = dict(k=1, stage="S1", seed=100, domain="if", beta=0, repeat=False, batch=8,
                  microbatch=2, length=2048, warmup_steps=10, learning_rate=1e-5, full=False)
    need(all(spec[k] == v for k, v in wanted.items()), "Changed production spec")
    need(event["job_id"] == job and event["status"] == "complete" and event["resume"] is None
         and event["steps"] == 96 and Path(event["adapter_root"]) == run.resolve()
         and all(event[k] == spec[k] for k in ("seed", "stage", "k", "model_id", "data_sha256")),
         "Wrong application event")
    model = model_fingerprint(base)
    require_pinned_source(base, model)
    need(model == spec["model_sha256"] and content_id(model) == spec["model_id"], "Base identity")
    data = Path("data/if_train.jsonl")
    need(spec["data_sha256"] == file_sha256(data) ==
         "514ba66be50175e3e63adfea2004ff1955628c3d3df4fe6f60dd6f71b42ecb02", "Wrong data")
    records = read_rows(data)
    hashes = {}
    for name in ("run.json", "execution.json", "metrics.jsonl", "reward_samples.jsonl"):
        hashes[name] = file_sha256(run/name)
        need(hashes[name] == file_sha256(sealed/name), "Changed source")
    for name in (job+".out", job+".gpu.csv"):
        hashes[name] = file_sha256(Path("logs")/name)
        need(hashes[name] == file_sha256(sealed/name), "Changed logs")
    rows, samples = read_rows(sealed/"metrics.jsonl"), read_rows(sealed/"reward_samples.jsonl")
    need(len(rows) == 96 and len(samples) == 6144 and all(r["finite"] for r in rows), "Coverage")
    order, n = audit(rows, 1, batch=8, samples=samples)
    expected = torch.randperm(len(records), generator=torch.Generator().manual_seed(100)).tolist()[:768]
    need(order == expected and n == 6144, "Prompt order")
    for i, s in enumerate(samples):
        record = records[order[i//8]]
        need(s["exposure_id"] == i and s["sample"] == i % 64 and s["group_id"] == i//8
             and s["rollout"] == s["step"] == i//64+1 and s["reward"] in (0, 1)
             and s["prompt"] == record["prompt"] and s["target"] == record["target"]
             and isinstance(s["completion"], str), "Invalid sample")
    report = dict(source_job=int(job), purpose="ARTIFACT_CHECK_ONLY", model_id=spec["model_id"],
                  hashes=hashes, steps=len(rows), prompts=len(order), responses=n,
                  active_groups=sum(r["active_groups"] for r in rows),
                  reward_sum=sum(r["reward_sum"] for r in rows), checkpoints={})
    for step in range(8, 97, 8):
        p = run / f"checkpoint-{step}"
        manifest = verify_manifest(p, sealed / f"checkpoint-{step}.sha256")
        rec = read(p/"checkpoint.json")
        state = read(p/"trainer_state.json")
        cfg = read(p/"adapter_config.json")
        need(rec == checkpoint_record(p, step, spec) and state["global_step"] == step
             and state["max_steps"] == 96 and cfg["r"] == 64
             and Path(cfg["base_model_name_or_path"]).resolve() == base.resolve(), "Checkpoint identity")
        weights = load_file(str(p/"adapter_model.safetensors"), device="cpu")
        need(weights and all(torch.isfinite(x).all() for x in weights.values()), "Nonfinite adapter")
        del weights
        def load(name):
            # Only this job's sealed private checkpoint files are used here.
            return torch.load(p/name, map_location="cpu", weights_only=name != "rng_state.pth")
        opt = load("optimizer.pt")
        need(opt["state"] and all(int(s["step"]) == step for s in opt["state"].values()),
             "Optimizer progress")
        del opt
        wave = load("cascade_rollout.pt")
        need(wave == dict(spec=spec, step=step, buffer=None) and load("scheduler.pt")["last_epoch"] == step
             and set(load("rng_state.pth")) == {"python", "numpy", "cpu", "cuda"}, "Saved state")
        report["checkpoints"][step] = dict(manifest=manifest, adapter_id=rec["adapter_id"],
                                           weights=file_sha256(p/"adapter_model.safetensors"))
        print("Verified", step, manifest, flush=True)
    return report


def check_attempts(raw, old, current, job, name):
    """Compare all observed S1 rows to separate, unmodified six-column captures."""
    from collections import Counter
    from hashlib import sha256

    need(sha256(old).hexdigest() == "61d9282cfcd406f621bf43d2b5af6b7db6bc6fda1aa368552d91bb550f4bacbd",
         "Changed original terminal evidence")
    expected = Counter((old.decode().splitlines() + current.decode().splitlines()))
    actual = Counter()
    for line in raw.decode().splitlines():
        jid, db, title, status, rc, start, end, elapsed = line.split("|")
        if jid == job:
            need(title == name, "Changed replacement job name")
        need(elapsed.isdigit(), "Unresolved S1 attempt")
        actual["|".join((jid, db, status, rc, start, end))] += 1
    need(actual == expected, "Unaccounted S1 attempt or missing allocation")


def inspect_replacement(run, sealed, base, original):
    from cascade.s1_source import seal

    origin = seal(run, None)
    job = origin["job_id"]
    attempts = sealed/"s1-attempts.psv"
    check_attempts(attempts.read_bytes(), original.read_bytes(), (run/"s1-terminal.sacct").read_bytes(),
                   job, run.name)
    for file in ("events.jsonl", "s1-terminal.sacct"):
        need(file_sha256(run/file) == file_sha256(sealed/file), "Changed terminal evidence")
    report = inspect(run, sealed, base, job)
    need(origin == seal(run, None), "Source changed while checking")
    report.update(attempts_sha256=file_sha256(attempts), sacct_sha256=origin["sacct_sha256"],
                  checkpoint_sha256=origin["checkpoint_sha256"])
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "sealed", "base", "original"):
        parser.add_argument(name, type=Path)
    report = inspect_replacement(**vars(parser.parse_args()))
    print(json.dumps(report, sort_keys=True))
