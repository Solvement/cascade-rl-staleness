"""Read a sealed fixed-microbatch experiment. No GPU, model or training imports."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(root):
    report = json.loads((root/"report.json").read_bytes())
    active = report["active"]
    if type(active) is not int or active not in range(32) or not report["tokens"]:
        raise ValueError("Invalid denominator or active index")
    rows = {}
    for item in report["runs"]:
        case, rep = item["condition"], item["rep"]
        if case not in ("single", "ordered") or rep not in range(1, 4) or (case, rep) in rows:
            raise ValueError("Unexpected repetition")
        data = (root/f"{case}-{rep}.jsonl").read_bytes()
        values = list(map(json.loads, data.splitlines()))
        if (hashlib.sha256(data).hexdigest() != item["sha256"] or item["initial"] != report["frozen"]
                or [r["micro"] for r in values] != ([active] if case == "single" else list(range(32)))
                or len(values) != item["count"]
                or item["final_gradient"] != values[-1]["accumulated"]["gradient"]):
            raise ValueError("Broken fixed-backward evidence")
        rows[case, rep] = {r["micro"]: r for r in values}
    if len(rows) != 6:
        raise ValueError("Missing repetition")
    return report, rows


def compare(left, right, *, cross_condition=False):
    if left["micro"] != right["micro"]:
        raise ValueError("Different microbatch")
    fields = ["inputs", "forward", "loss_hash"]
    if not cross_condition:
        fields = ["rng_before", *fields, "rng_after"]
    changes = [k for k in fields if left[k] != right[k]]
    for part in ("backward",) if cross_condition else ("backward", "accumulated"):
        a, b = left[part], right[part]
        if set(a["by_parameter"]) != set(b["by_parameter"]):
            raise ValueError("Different parameter roster")
        names = [k for k in sorted(a["by_parameter"]) if a["by_parameter"][k] != b["by_parameter"][k]]
        if bool(names) != (a["gradient"] != b["gradient"]):
            raise ValueError("Incoherent gradient hashes")
        if names:
            changes.append(dict(layer=part, count=len(names), first_by_name=names[0]))
        if not cross_condition:
            changes.extend(part+"."+k for k in ("cpu_norm", "norms") if a[k] != b[k])
    return changes


def assess(root, reference=None):
    report, runs = read(root)
    active = report["active"]
    differences = []
    totals = Counter()
    for case in ("single", "ordered"):
        for rep in (2, 3):
            for i, row in runs[case, rep].items():
                diff = compare(runs[case, 1][i], row)
                if diff:
                    differences.append(dict(case=case, rep=rep, micro=i, changes=diff))
                    totals.update((case+"."+(x["layer"] if isinstance(x, dict) else x) for x in diff))
    same_index = [dict(rep=rep, micro=active, previous=list(range(active)),
                       changes=compare(runs["single", rep][active], runs["ordered", rep][active],
                                       cross_condition=True)) for rep in range(1, 4)]
    between = []
    if reference:
        orig, ref = read(reference)
        if any(orig[k] != report[k] for k in ("frozen", "active", "tokens", "source_sha256")):
            raise ValueError("Controlled inputs changed between settings")
        for name, series in runs.items():
            for i, value in series.items():
                diff = compare(ref[name][i], value)
                if diff:
                    between.append(dict(case=name[0], rep=name[1], micro=i, changes=diff))
    return dict(job=report["job"], denominator=report["tokens"], single_vs_ordered=same_index,
                within=differences, totals=totals, reduction_instability=report["reduction_instability"],
                cross_setting=between)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.reference), sort_keys=True, allow_nan=False))
