"""Select a blind packet from the 16 consumed k=8 math diagnostic updates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import secrets

from hpc.summarize import audit, read_rows


def require(condition):
    if not condition:
        raise ValueError("Incomplete or inconsistent k=8 diagnostic evidence")


def selection(batch):
    require(type(batch) is int and batch in (8, 16))

    def rank(i):
        g = i // 8
        return sha256(f"math-audit-20261212/{g}/{i}".encode()).digest(), str(g), str(i)

    candidates = [min(range(8*g, 8*g+8), key=rank) for g in range(batch * 16)]
    return sorted(candidates, key=rank)[:50]


def prepare(run, data, model_id, batch, private, blind):
    chosen = selection(batch)
    require(not private.exists() and not blind.exists() and private.resolve().parent != blind.resolve().parent)
    files = {name: run / name for name in ("metrics.jsonl", "reward_samples.jsonl", "run.json",
                                         "execution.json", "checkpoint-16/checkpoint.json")}
    files["data"] = data
    hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    config, event, checkpoint = [json.loads(files[key].read_bytes()) for key in
                                 ("run.json", "execution.json", "checkpoint-16/checkpoint.json")]
    require(event["status"] == "complete" and event["steps"] == checkpoint["step"] == 16
            and event["job_id"] and event["model_id"] == config["model_id"] == checkpoint["model_id"] == model_id
            and event["data_sha256"] == config["data_sha256"] == hashes["data"]
            and config["stage"] == event["stage"] == "G0" and config["domain"] == "math"
            and config["repeat"] is False and config["batch"] == batch and config["k"] == event["k"] == 8
            and (run / "checkpoint-16/cascade_rollout.pt").is_file())
    metrics, records, questions = map(read_rows, (files["metrics.jsonl"], files["reward_samples.jsonl"], data))
    require(len(metrics) == 16 and len(records) == batch * 16 * 8)
    require(all(m["finite"] is True and m["seed"] == config["seed"] == event["seed"]
                and m["stage"] == "G0" and m["model_id"] == model_id and m["k"] == 8
                and m["repeat"] is False for m in metrics))
    _, consumed = audit(metrics, 8, batch=batch, samples=records)
    require(consumed == len(records))
    for i, row in enumerate(records):
        wave, within = divmod(i, batch * 64)
        expected = dict(exposure_id=i, group_id=i//8, sample=within, rollout=wave+1,
                        step=8*wave+1, first_exposure_step=i//(batch*8)+1)
        require(all(type(row[k]) is int and row[k] == v for k, v in expected.items()))
        j = row["prompt_id"]
        require(type(j) is int and 0 <= j < len(questions)
                and row["prompt"] == questions[j]["prompt"] and row["target"] == questions[j]["target"]
                and isinstance(row["completion"], str)
                and type(row["reward"]) in (int, float) and row["reward"] in (0, 1))
    packet = []
    mapping = {}
    for i in chosen:
        key = secrets.token_hex(12)
        mapping[key] = i
        r = records[i]
        packet.append(dict(case_id=key, prompt=r["prompt"], completion=r["completion"], reference=r["target"]))
    require(len(mapping) == 50 and len(set(i//8 for i in chosen)) == 50)
    secrets.SystemRandom().shuffle(packet)
    content = (json.dumps(packet, ensure_ascii=False, indent=2) + "\n").encode()
    counts = [sum(records[i]["rollout"] == wave for i in chosen) for wave in (1, 2)]
    report = dict(blind_sha256=sha256(content).hexdigest(), waves=counts, cases=50)
    with private.open("xb") as out:
        out.write(json.dumps(dict(report, mapping=mapping, inputs=hashes, job=event["job_id"],
                                  model_id=model_id, seed=config["seed"], batch=batch)).encode())
    with blind.open("xb") as out:
        out.write(content)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "data", "private", "blind"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(8, 16), required=True)
    parser.add_argument("--model-id", required=True)
    args = parser.parse_args()
    from cascade.continuity import evaluation_identity
    evidence = evaluation_identity(args.run/"checkpoint-16", 16)
    require(args.batch == 8 and evidence["attempt_id"] and args.model_id == json.loads(
        (args.run/"run.json").read_bytes())["model_id"])
    print(json.dumps(prepare(**vars(args))))
