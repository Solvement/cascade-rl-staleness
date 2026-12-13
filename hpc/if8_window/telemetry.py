"""Independent device samples and frozen IF8 reward schema. No hardware access."""
import json
import os
from dataclasses import asdict, dataclass

from .policy import require

LOG = "device.jsonl"
CAP = 36864
GAP_NS = 5_000_000_000
STEPS = 8


@dataclass(frozen=True)
class Observation:
    seq: int
    monotonic_ns: int
    used_mib: int


@dataclass(frozen=True)
class Reading:
    seq: int
    monotonic_ns: int
    completed: int
    used_mib: int
    unit: str = "MiB"


class Coverage:
    def __init__(self, start_ns):
        require(type(start_ns) is int and start_ns > 0, "Bad telemetry start")
        self.start = self.last = start_ns
        self.step = self.count = self.peak = 0

    def add(self, event, observed):
        require(isinstance(event, Reading), "Missing structured device observation")
        require(type(event.seq) is int and event.seq == self.count + 1 and
                type(event.monotonic_ns) is int and 0 < event.monotonic_ns - self.last <= GAP_NS,
                "Duplicate, missing or delayed observation")
        require(type(event.completed) is int and self.step <= event.completed <= self.step + 1
                and event.completed == observed and 0 <= observed <= STEPS,
                "Missing or inconsistent optimizer coverage")
        require(event.unit == "MiB" and type(event.used_mib) is int and 0 < event.used_mib <= CAP,
                "Device memory outside 1..36864 MiB")
        self.last, self.step = event.monotonic_ns, event.completed
        self.count, self.peak = event.seq, max(self.peak, event.used_mib)

    def finish(self, end_ns):
        require(self.step == STEPS and type(end_ns) is int and 0 <= end_ns - self.last <= GAP_NS,
                "Incomplete device coverage")
        return dict(start_ns=self.start, end_ns=end_ns, count=self.count,
                    peak_mib=self.peak, unit="MiB", completed=self.step)


def append(stream, event):
    require(isinstance(event, Reading), "Missing structured device observation")
    stream.write(json.dumps(asdict(event), allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def rows(path):
    require(path.is_file() and not path.is_symlink(), "Missing evidence")
    with path.open("rb") as source:
        for line in source:
            require(line.endswith(b"\n"), "Truncated evidence")
            value = json.loads(line)
            require(isinstance(value, dict), "Malformed evidence")
            yield value


def audit(samples, metrics):
    require(len(samples) == 512 and len(metrics) == STEPS, "Incomplete reward evidence")
    seen = set()
    for i, row in enumerate(samples):
        group, step = i // 8, i // 64 + 1
        indices = dict(exposure_id=i, group_id=group, step=step, first_exposure_step=step,
                       sample=i % 64, rollout=step)
        require(all(type(row.get(k)) is int and row[k] == v for k, v in indices.items()),
                "Damaged sample identity")
        require(type(row.get("reward")) in (int, float) and row["reward"] in (0, 1)
                and isinstance(row.get("completion"), str), "Invalid response or score")
        pid, prompt, target = (row.get(k) for k in ("prompt_id", "prompt", "target"))
        require(type(pid) is int and pid >= 0 and isinstance(prompt, str) and prompt.strip()
                and isinstance(target, str), "Invalid prompt")
        if i % 8 == 0:
            require(pid not in seen and isinstance(json.loads(target), dict), "Duplicate or invalid group")
            seen.add(pid)
            head = pid, prompt, target
        require((pid, prompt, target) == head, "Group prompt changed")
    for index, m in enumerate(metrics):
        part = samples[index*64:(index+1)*64]
        total = sum(r["reward"] for r in part)
        require(type(m.get("step")) is int and m["step"] == index+1 and
                m.get("reward_count") == 64 and m.get("reward_sum") == total > 0 and
                len(m.get("groups", ())) == 8, "Broken update")
        for j, g in enumerate(m["groups"]):
            gid = index*8+j
            require(g.get("group_id") == gid and g.get("prompt_id") == part[j*8]["prompt_id"]
                    and g.get("exposure_ids") == list(range(gid*8, gid*8+8)), "Wrong metric group")
        reserved = m.get("peak_reserved_memory_bytes")
        require(type(reserved) is int and 0 < reserved <= CAP * 2**20, "Framework reserved bytes")


def replay(out, summary, draft):
    """Recompute from the hashed streams. No dependence on in-memory training state."""
    metrics = list(rows(out / "metrics.jsonl"))
    audit(list(rows(out / "reward_samples.jsonl")), metrics)
    coverage = Coverage(summary["start_ns"])
    for record in rows(out / LOG):
        require(record.keys() == Reading.__annotations__.keys(), "Unexpected device fields")
        sample = Reading(**record)
        coverage.add(sample, sample.completed)
    require(coverage.finish(summary["end_ns"]) == summary and
            type(draft.get("job_peak_mib")) is int and draft["job_peak_mib"] == coverage.peak,
            "Device summary mismatch")
