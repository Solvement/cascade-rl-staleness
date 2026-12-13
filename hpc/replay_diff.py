"""Describe the first divergence of the isolated S1 continuation. Never relax exact equality."""
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path


def digest(value):
    return sha256(value.encode("utf-8")).hexdigest()


def rows(directory, name, limit):
    with (directory / (name + ".jsonl")).open(encoding="utf-8") as f:
        return [json.loads(line) for line in islice(f, limit)]


def compare(a, b, ma, mb):
    if len(a) != 1024 or len(b) != 1024 or a[:512] != b[:512] or ma[:8] != mb[:8]:
        raise ValueError("Unexpected replay prefix or length")
    if len(ma) != 16 or len(mb) != 16:
        raise ValueError("Expected exactly sixteen update records")
    private, summary = [], []
    for step in range(9, 17):
        x, y = ma[step - 1], mb[step - 1]
        if (x["step"] != step or y["step"] != step or x["groups"] != y["groups"]
                or x["seed"] != 100 or y["seed"] != 100):
            raise ValueError("Optimizer step, group or seed mismatch")
        first = None
        different = up = down = 0
        for i in range((step - 1) * 64, step * 64):
            left, right = a[i], b[i]
            keys = set(left) | set(right)
            if (left["exposure_id"] != i or left["group_id"] != i // 8 or left["sample"] != i % 64
                    or not left["first_exposure_step"] == left["step"] == left["rollout"] == step
                    or any(left[k] != right[k] for k in keys - {"completion", "reward"})):
                raise ValueError("Response identity differs")
            text1, text2 = left["completion"], right["completion"]
            if text1 != text2:
                different += 1
                if first is None:
                    pos = next((j for j, (c, d) in enumerate(zip(text1, text2)) if c != d),
                               min(len(text1), len(text2)))
                    first = dict(exposure=i, group=i//8, sample=i%64, char_offset=pos)
            elif left["reward"] != right["reward"]:
                raise ValueError("Different rewards on identical completions")
            up += left["reward"] < right["reward"]
            down += left["reward"] > right["reward"]
            private.append(dict(step=step, exposure=i, group=i//8, sample=i%64, prompt_id=left["prompt_id"],
                                prompt_hash=digest(left["prompt"]), derived_seed=100*1_000_003+i,
                                text=[digest(text1), digest(text2)], reward=[left["reward"], right["reward"]]))
        summary.append(dict(step=step, different=different, first=first, up=up, down=down,
                            rewards=[x["reward_sum"], y["reward_sum"]],
                            grad_norm=[x["grad_norm"], y["grad_norm"]],
                            tokens=[x["dapo_tokens"], y["dapo_tokens"]]))
    return private, summary


if __name__ == "__main__":
    src, dst = Path("runs/v22-S1-k1-s100-b8"), Path("runs/diagnostic-s1-76343-resume8")
    if (src / "run.json").read_bytes() != (dst / "run.json").read_bytes():
        raise ValueError("Resume spec differs")
    matches, summary = compare(rows(src, "reward_samples", 1024), rows(dst, "reward_samples", 1025),
                               rows(src, "metrics", 16), rows(dst, "metrics", 17))
    detail = json.dumps(matches, sort_keys=True).encode()
    with (dst / "private-comparison.json").open("xb") as f:
        f.write(detail)
    print(json.dumps(dict(steps=summary, private_sha256=sha256(detail).hexdigest()), indent=2))
