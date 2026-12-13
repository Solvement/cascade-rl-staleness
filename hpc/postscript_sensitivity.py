"""Offline S1 sensitivity check. No raw responses, prompts or group IDs in the report."""
import argparse
import hashlib
import json
from pathlib import Path

from cascade.ifevalg.instructions import PostscriptChecker
from cascade.rewards import _answer_text, score_if


def compare(data, steps):
    rows = [json.loads(line) for line in data.splitlines()]
    if steps < 1 or len(rows) != steps * 64:
        raise ValueError("Expected 64 S1 responses per update")
    counts = [[0, 0], [0, 0]]
    transitions = [[0, 0], [0, 0]]
    active = changed = 0
    for i in range(0, len(rows), 8):
        group = rows[i:i + 8]
        for j, row in enumerate(group, i):
            if (row["exposure_id"] != j or row["group_id"] != i // 8 or row["step"] != i // 64 + 1
                    or row["sample"] != j % 64 or row["first_exposure_step"] != row["step"]
                    or row["rollout"] != row["step"] or row["prompt_id"] != group[0]["prompt_id"]
                    or row["target"] != group[0]["target"] or row["reward"] not in (0, 1)):
                raise ValueError("Invalid S1 group")
        before = [int(row["reward"]) for row in group]
        was = int(len(set(before)) > 1)
        active += was
        target = json.loads(group[0]["target"])
        if target["func_name"] != "verify_postscript":
            continue
        checker = PostscriptChecker("detectable_content:postscript")
        checker.build_description(postscript_marker=target["postscript_marker"])
        after = []
        for row, recorded in zip(group, before, strict=True):
            if score_if(row["completion"], row["target"]) != recorded:
                raise ValueError("Frozen postscript replay differs")
            answer = _answer_text(row["completion"])
            alternate = int(bool(answer) and checker.check_following(answer))
            counts[recorded][alternate] += 1
            after.append(alternate)
        changed += int(before != after)
        transitions[was][int(len(set(after)) > 1)] += 1
    return dict(scope="post hoc postscript sensitivity only", steps=steps, source_sha256=hashlib.sha256(data).hexdigest(),
                responses=len(rows), groups=len(rows)//8, postscript_groups=sum(map(sum, transitions)),
                changed_groups=changed, reward_recorded_to_native=counts,
                active_recorded_to_native=transitions, active_before=active,
                active_after=active + transitions[0][1] - transitions[1][0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--steps", type=int, choices=(8, 96), required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.samples.read_bytes(), args.steps)
    with args.report.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(result, indent=2) + "\n")
