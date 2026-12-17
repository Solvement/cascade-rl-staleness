"""Rebuild the panels, train the policy, and score blind predictions in separate steps."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
ROOT = Path.home() / "acquired-routing-work"


def build(args):
    """Rebuild panels in time order, including the historical deduplication pool."""
    import confirm_split
    import split
    from prior import cfpb, later
    from storage import DATA, EXPECTED, panel, read_archive

    if DATA.exists() and any(DATA.iterdir()):
        raise FileExistsError("Supply a new empty --data directory to build the panels.")
    DATA.mkdir(parents=True, exist_ok=True)
    for i in range(2):
        cfpb.get(i)
    cfpb.combine()
    split.create()
    later.build(read_archive(later.SOURCE, later.SIZE))
    final = confirm_split.assemble()
    for key, path in confirm_split.PATHS.items():
        path.write_bytes(later.serial(final[key]))
    for name in EXPECTED["panels"]:
        print("Verified input SHA-256", name, len(panel(name)), flush=True)


def extract(model, tag, cache, items):
    """Match the original batch grouping and menu order for each extraction."""
    import features
    from split import tasks

    catalog = tasks
    if tag == "hidden":
        catalog = {d: ("Financial product", issues) for d, (_, issues) in tasks.items()}
    # No labels in the Qwen input even for training examples.
    prompt_rows = {k: {"task": v["task"], "text": v["text"]} for k, v in items.items()}
    features.extract(model, prompt_rows, catalog, cache)


def fetch(model, tag, directory, items):
    import torch

    path = directory / (tag + ".pt")
    if not path.exists():
        if model is None or not torch.cuda.is_available():
            raise ValueError(
                f"No {path.name}. Supply --model and CUDA, or use an existing --features directory."
            )
        directory.mkdir(parents=True, exist_ok=True)
        extract(model, tag, path, items)
        torch.cuda.empty_cache()
    values = torch.load(path, weights_only=True, map_location="cpu")
    if set(values) != set(items) or any(
        v["x"].shape != (2, 8192) or v["z"].shape != (2, 4) for v in values.values()
    ):
        raise ValueError(f"Wrong cache structure in {path.name}")
    return values


def predict(root, held, feats, device):
    """Score both views. Only the Oracle comparator reads product metadata here."""
    import head
    import torch
    from envelope import RULES
    from envelope import predict as apply_gate

    dest = root / "scores"
    dest.mkdir()
    ids = sorted(held)
    x, z = [torch.stack([feats[k][a] for k in ids]).to(device) for a in ("x", "z")]
    products = torch.tensor([held[k]["task"] == "b" for k in ids], device=device)

    def save(name, seed, pred, alpha=None):
        doc = dict(
            stage=name,
            seed=seed,
            logits=dict(zip(ids, pred.tolist())),
            gate=None if alpha is None else dict(zip(ids, alpha.tolist())),
        )
        (dest / f"{name}-{seed}.json").write_text(
            json.dumps(doc, allow_nan=False, separators=(",", ":")), encoding="utf8"
        )

    save("base", 101, z)
    for seed in head.SEEDS:
        for arm in ("a", "b") + head.ARMS + RULES:
            state_path = root / ("merged" if arm in RULES else "heads") / f"{arm}-{seed}.pt"
            state = torch.load(state_path, map_location=device, weights_only=True)
            if arm in RULES:
                p, g = apply_gate(
                    head.matrix(x, state["mu"], state["sd"]),
                    head.initial(z),
                    state,
                    products if arm == "oracle" else None,
                )
            else:
                p, g = head.predict(state, x, z), None
            save(arm, seed, p, g)
    print("Predictions", len(list(dest.glob("*.json"))), "files in", dest, flush=True)


def run(args):
    """Extract or reuse frozen features, train heads and gates, write blind predictions."""
    import envelope
    import head
    import torch
    from storage import panel

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    train = panel("train")
    held = panel("confirm")
    if train.keys() & held.keys() or any(set(v) != {"task", "text"} for v in held.values()):
        raise ValueError("Unexpected held-out fields or training overlap")
    for tag in args.conditions:
        root = args.out / tag
        if root.exists():
            raise FileExistsError(f"{root} already exists. Choose a fresh --out.")
        # Visible scores were extracted from separate chronological batches.
        # Hidden prompts were rebuilt with the product removed at both stages.
        if tag == "visible":
            past = {**train, **panel("test"), **panel("later")}
            inputs = fetch(args.model, "features", args.features, past)
            final = fetch(args.model, tag, args.features, held)
        else:
            inputs = final = fetch(args.model, tag, args.features, {**train, **held})

        heads = root / "heads"
        merged = root / "merged"
        merged.mkdir(parents=True)
        feat = args.features / ("features.pt" if tag == "visible" else "hidden.pt")
        meta = dict(
            condition=tag,
            torch=torch.__version__,
            device=device,
            source_sha256=hashlib.sha256(feat.read_bytes()).hexdigest(),
        )
        head.run(inputs, train, heads, device, meta=meta)
        # Gate training receives no validation or test records.
        logs = {
            (a, s): json.loads((heads / f"{a}-{s}.json").read_bytes())
            for a in ("a", "plain", "cross", "random")
            for s in head.SEEDS
        }
        weights = {
            (a, s): torch.load(heads / f"{a}-{s}.pt", weights_only=True, map_location="cpu")
            for a in ("a", "plain")
            for s in head.SEEDS
        }
        sizes = {}

        def save_gate(arm, seed, state, keys):
            name = f"{arm}-{seed}"
            sizes[name] = len(keys)
            torch.save(
                {k: v.cpu() if torch.is_tensor(v) else v for k, v in state.items()},
                merged / (name + ".pt"),
            )

        envelope.evaluate({k: inputs[k] for k in train}, train, logs, weights, device, save_gate)
        (merged / "memory_sizes.json").write_text(json.dumps(sizes, indent=2), encoding="utf8")
        predict(root, held, final, device)


def score(args):
    """Join blinded outputs to the answer key only after all predictions exist."""
    import numpy as np
    from storage import panel

    from scores.export import from_records

    destination = args.out / "scores"
    destination.mkdir(exist_ok=True, parents=True)
    truth = panel("confirm_truth")
    for tag in args.conditions:
        records = {}
        for file in (args.out / tag / "scores").glob("*.json"):
            row = json.loads(file.read_bytes())
            pair = row["stage"], row["seed"]
            if pair in records:
                raise ValueError(f"Duplicate result {pair}")
            records[pair] = row
        if len(records) != 67:
            raise ValueError(f"{tag} has {len(records)} of 67 expected predictions")
        result = from_records(records, truth)
        path = destination / (tag + ".npz")
        np.savez_compressed(path, **result)
        print("Wrote", path, len(result), "arrays")


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    if os.name == "posix":
        os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(required=True)
    for action in (build, run, score):
        p = cmd.add_parser(action.__name__, help=action.__doc__)
        p.set_defaults(action=action)
        p.add_argument("--data", type=Path, default=ROOT / "data", help="Processed panels")
        if action == build:
            p.add_argument(
                "--archives",
                type=Path,
                help="Offline directory of the three original CFPB archives",
            )
        else:
            p.add_argument("--condition", choices=["visible", "hidden", "both"], default="both")
            p.add_argument("--out", type=Path, default=ROOT / "out", help="Local training output")
        if action == run:
            p.add_argument("--model", type=Path, help="Local Qwen3.5-2B directory for cache misses")
            p.add_argument(
                "--features",
                type=Path,
                default=ROOT / "features",
                help="Directory of frozen PyTorch caches",
            )
            p.add_argument(
                "--device",
                choices=["cpu", "cuda"],
                help="Policy device. Feature extraction always uses CUDA.",
            )
    args = cli.parse_args()
    os.environ["ROUTING_DATA"] = str(args.data.expanduser().resolve())
    if args.action == build:
        if args.archives:
            os.environ["ROUTING_ARCHIVES"] = str(args.archives.expanduser().resolve())
    else:
        args.conditions = ("visible", "hidden") if args.condition == "both" else (args.condition,)
        args.out = args.out.expanduser().resolve()
        if args.action == run:
            args.features = args.features.expanduser().resolve()
            if args.model:
                args.model = args.model.expanduser().resolve()
    args.action(args)


if __name__ == "__main__":
    main()
