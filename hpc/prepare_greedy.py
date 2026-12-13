"""CPU-only B0 preparation, verify immutable shard bytes before publishing a ready record."""
import json
import os
from pathlib import Path
from time import time

from huggingface_hub import hf_hub_download

from cascade import b0
from cascade.b0_assets import STAGES, PINS, check_weights, load_assets, model_dir, prepare_metadata, fingerprint
from cascade.b0_production import DEFAULT_ROOT, DEFAULT_EVAL, commit_file


def prepare(root=DEFAULT_ROOT):
    prepare_metadata(root)
    protocol, _, _ = load_assets(root, DEFAULT_EVAL)
    for stage in STAGES:
        info = PINS["stages"][stage]
        path = model_dir(root, stage)
        for name, spec in info["shards"].items():
            dest = path / name
            if not dest.exists():
                cached = model_dir(b0.DEFAULT_ASSETS, stage) / name
                if not cached.is_file():
                    cached = Path(hf_hub_download(b0.MODEL_REPO, f"{info['folder']}/{name}",
                                                  revision=b0.MODEL_REVISION, token=False))
                check_weights(cached.parent, {name: spec})
                dest.symlink_to(cached.absolute())
        check_weights(path, info["shards"])
        print("verified", stage, len(info["shards"]), sum(s["bytes"] for s in info["shards"].values()),
              flush=True)
    record = dict(revision=b0.MODEL_REVISION, protocol=fingerprint(protocol), checked_at=time(),
                  job_id=os.environ.get("SLURM_JOB_ID"))
    mark = root / "verified-shards.json"
    if mark.exists():
        if json.loads(mark.read_bytes())["protocol"] != record["protocol"]:
            raise ValueError("Incompatible prior B0 protocol")
    else:
        commit_file(mark, record)
    print(json.dumps(record))


if __name__ == "__main__":
    prepare()
