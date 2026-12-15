"""Recompute D1 descriptive tables. Standard library, no model or network."""
import csv
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
KEYS = {
    "ifeval": "IFEval (strict prompt)",
    "math500": "MATH-500",
    "ifbench": "IFBench",
    "gsm8k": "GSM8K",
    "mmlu_redux": "MMLU-Redux (invalid: format mismatch)",
}
BITS = ("00", "01", "10", "11")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def table(name):
    with (HERE / name).open(encoding="ascii", newline="") as src:
        return list(csv.DictReader(src))


def cells(rows):
    """Preserve the paired margins even when conditioning on a second attribute."""
    totals = Counter()
    for r in rows:
        totals[r["pass_bits"]] += int(r["count"])
    return tuple(totals[key] for key in BITS)


def gain(rows):
    _, wins, losses, _ = cells(rows)
    return wins - losses


def gate(base, s1):
    check(all(type(x) is int and 0 <= x <= 541 for x in (base, s1)), "bad margin")
    return s1 - base >= 28


def evaluate(rows, repeat, recorded):
    check(len(rows) == len({tuple(r.values())[:-1] for r in rows}), "duplicate cell")
    for r in rows:
        parsed = r["parsed_bits"]
        check(r["task"] in KEYS and r["cap_bits"] in BITS and
              r["pass_bits"] in BITS and int(r["count"]) > 0, "invalid cell")
        if r["task"] in ("gsm8k", "mmlu_redux"):
            check(parsed in BITS and all(a <= b for a, b in zip(r["pass_bits"], parsed)),
                  "scored correct with no parse")
        else:
            check(parsed == "-", "unexpected parse field")
    print("                      00  01  10  11    base    S1   net     pp    capped   neither (loss/gain)")
    result = {}
    for task, key in KEYS.items():
        subset = [r for r in rows if r["task"] == task]
        a, b, c, d = cells(subset)
        n = a + b + c + d
        base, s1 = c + d, b + d
        old = repeat["tasks"][key]
        check((n, base) == (old["n"], old["a40_pass"]), "different base or panel")
        caps = [sum(int(r["count"]) for r in subset if r["cap_bits"][i] == "1")
                for i in (0, 1)]
        clean = cells([r for r in subset if r["cap_bits"] == "00"])
        print(f"{task:17} {a:5} {b:3} {c:3} {d:3} {base:7} {s1:5} {b-c:+5} "
              f"{100*(b-c)/n:+6.2f}  {caps[0]:3}/{caps[1]:<3}  "
              f"{sum(clean):5} ({clean[2]}/{clean[1]})")
        result[task] = (a, b, c, d)
        if task in ("gsm8k", "mmlu_redux"):
            for bits in BITS:
                block = [r for r in subset if r["parsed_bits"] == bits]
                print(f"  parsed {bits}: n={sum(cells(block))}, net={gain(block):+d}")
        if task == "ifeval":
            check(recorded == dict(n=n, base_correct=base, s1_correct=s1,
                                   required_gain=28, passed=gate(base, s1))
                  and type(recorded["passed"]) is bool, "gate inconsistency")
    check(sum(map(sum, result.values())) == 2960, "wrong total")
    return result


def training(rows, meta):
    check([int(r["step"]) for r in rows] == list(range(1, 97)), "incomplete steps")
    for r in rows:
        check(isfinite(float(r["seconds"])) and float(r["seconds"]) > 0, "bad time")
        for key, limit in (("rewarded", 64), ("mixed_groups", 8), ("truncated", 64),
                           ("tokens", 64*2048), ("ppo_clip_hits", int(r["tokens"])),
                           ("sampler_cap_hits", int(r["tokens"]))):
            check(0 <= int(r[key]) <= limit, key)
    for start, end in [(0, 24), (24, 48), (48, 72), (72, 96), (0, 96)]:
        block = rows[start:end]
        print(f"updates {start+1:2}-{end}",
              {k: sum(int(r[k]) for r in block) for k in rows[0]
               if k not in ("step", "seconds")})
    seconds = [float(r["seconds"]) for r in rows]
    check(sum(seconds) <= meta["stage_seconds"] <= meta["controller_seconds"], "clock order")
    print(f"Step seconds total {sum(seconds):.6f}, mean {mean(seconds):.6f}, "
          f"first eight {mean(seconds[:8]):.6f}")
    print("Steps without mixed groups", sum(int(r["mixed_groups"]) == 0 for r in rows))


def main():
    meta = json.loads((HERE / "d1-checks.json").read_bytes())
    repeat = json.loads((HERE / "cross-gpu-base.json").read_bytes())
    evaluate(table("d1-cells.csv"), repeat, meta["gate"])
    training(table("d1-steps.csv"), meta)
    for task, (a, b, c, d) in meta["instructions"].items():
        print(f"{task} nested checks {c+d} -> {b+d} of {a+b+c+d}")
    for domain in ("if", "math"):
        x = meta["kl_self"][domain]
        check(x["n_responses"] == 1024 and x["n_active_tokens"] > 0 and
              x["forward_kl_nats_sum"] == 0, "S1 self-check")
        print(domain, "S1 self-check", x["n_active_tokens"], "tokens")
    g = meta["gate"]
    print("S1 gain", g["s1_correct"] - g["base_correct"], "required", g["required_gain"],
          "passed", g["passed"])
    print("No math arms. No language-model schedule estimate.")


if __name__ == "__main__":
    main()
