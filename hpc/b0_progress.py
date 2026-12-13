"""Read-only operational totals from committed B0 batches and their matching Slurm logs."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(data):
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def progress(work, logs):
    protocol = json.loads((work / "protocol.json").read_bytes())
    runtime = json.loads((work / "runtime.json").read_bytes())
    if (protocol["kind"] != "EXPERIMENT" or protocol["timing_only"] or protocol["enable_thinking"]
            or protocol["context"] != 32768 or protocol["native_eos_token_id"] != 151645
            or runtime["generation_config_fields"] != {"eos_token_id": 151645}):
        raise ValueError("Wrong campaign settings")
    campaign_id = digest([protocol, runtime])
    times = {}
    for log in logs:
        with log.open(encoding="utf-8") as f:
            for line in f:
                if not line.startswith("{") or not line.endswith("}\n"):
                    continue
                item = json.loads(line)
                if item.get("phase") == "generate_and_score":
                    times[item["batch"]] = item
    result = {}
    for path in sorted(work.glob("*-*.json")):
        record = json.loads(path.read_bytes())
        cells = record["cells"]
        if digest(cells) != record["sha256"] or any(c["campaign_id"] != campaign_id for c in cells):
            raise ValueError("Mixed or corrupt batch")
        stage, mode = cells[0]["stage"], cells[0]["mode"]
        row = result.setdefault(f"{stage}/{mode}", dict(batches=0, responses=0, truncated=0, eos=0,
                              contains_pad=0, timed_batches=0, seconds=0., max_batch_seconds=0.,
                              completion_tokens=0, max_completion_tokens=0))
        row["batches"] += 1
        row["responses"] += len(cells)
        for c in cells:
            row["truncated"] += int(c["truncated"])
            row["eos"] += int(c["response_token_ids"][-1] == 151645)
            row["contains_pad"] += int(151643 in c["response_token_ids"])
            row["completion_tokens"] += c["response_tokens"]
            row["max_completion_tokens"] = max(row["max_completion_tokens"], c["response_tokens"])
        if path.name in times:
            item = times[path.name]
            if (item["n"] != len(cells) or item["active_tokens"] != sum(c["response_tokens"] for c in cells)
                    or item["stage"] != stage or item["seed"] != cells[0]["seed"]):
                raise ValueError("Timing does not match committed batch")
            row["timed_batches"] += 1
            row["seconds"] += item["seconds"]
            row["max_batch_seconds"] = max(row["max_batch_seconds"], item["seconds"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(progress(args.work, args.logs), sort_keys=True))
