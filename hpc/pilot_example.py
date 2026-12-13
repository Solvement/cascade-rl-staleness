"""e409 interchange, synthetic inputs only. No model, deployment or job submission."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

from cascade import continuity as c, pilot_evidence as pe, register
from cascade.provenance import file_sha256
from hpc.continuity_example import complete, condition, failure, schedule, write_lines


def inputs(name, i):
    # Reconstruct the independent 88b3f8a synthetic roster with its exact field order.
    prompt = f"SYNTHETIC {name} — {i}"
    if name in ("ifeval", "ifbench"):
        return dict(id=str(i), key=i, prompt=prompt, instruction_ids=["a", "b"], kwargs=[{}, {}])
    if name == "mmlu_redux":
        return dict(id=str(i), subject="SYNTHETIC", prompt=prompt, target="A")
    return dict(id=str(i), prompt=prompt, target="42")


def score(task, item, response, assets):
    result = dict(correct=response == "SYNTHETIC PASS")
    if "key" in item:
        result["instruction_correct"] = [True, result["correct"]]
    return result


def contract():
    fixture = deepcopy(pe.FROZEN)
    records = {}
    for name, pin in fixture["benchmarks"].items():
        rows = records[name] = [inputs(name, i) for i in range(pin["rows"])]
        pin["sha256"] = c.digest("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows).encode())
        fixture["source_revisions"][name] = ["SYNTHETIC", name]
    return fixture, records


def emit_panel(directory, records, p, wins, binding, cp):
    directory.mkdir()
    traces, metrics = [], {}
    for name in ("ifeval", "math500", "ifbench", "gsm8k", "mmlu_redux"):
        n = len(records[name])
        correct = wins if name == "math500" else n//2
        metrics[name] = dict(correct=correct, n=n, accuracy=correct/n, response_tokens=n,
                             dataset_sha256=pe.FROZEN["benchmarks"][name]["sha256"])
        if name in ("ifeval", "ifbench"):
            metrics[name]["instruction_strict_accuracy"] = (n+correct)/(2*n)
        for i, row in enumerate(records[name]):
            response = "SYNTHETIC PASS" if i < correct else "SYNTHETIC FAIL"
            traces.append(dict(row, **binding, benchmark=name, response=response, answer=response,
                               response_tokens=1, s1_source_id=p["s1_source_id"], **score(name, row, response, None)))
    write_lines(directory/"traces.jsonl", traces)
    acc = [m["accuracy"] for m in metrics.values()]
    c.publish(directory/"summary.json", dict(
        pe.FROZEN["greedy"], **binding, fixture="SYNTHETIC", schema="cascade-eval-v2.1",
        stage="P1" if binding else "S1", model="SYNTHETIC", model_id=p["stage1_id"],
        s1_source_id=p["s1_source_id"], adapter_id=cp.get("adapter_id"), adapter=cp.get("adapter"),
        formal=True, panel_role="full", panel_scope="full", panel_complete=True, step=48 if binding else 0,
        panel_contract_id=c.identity(pe.FROZEN), traces_sha256=file_sha256(directory/"traces.jsonl"),
        metrics=metrics, panel=dict(mean_accuracy=sum(acc)/len(acc), worst_accuracy=min(acc)),
        benchmark_sources=pe.FROZEN["source_revisions"]))


def example(root):
    if root.drive or root.resolve().drive:
        # The two 64-hex path components exceed legacy Windows MAX_PATH in a worktree.
        root = Path("\\\\?\\" + str(root.resolve()).removeprefix("\\\\?\\"))
    root.mkdir(exist_ok=False)
    (root/"runs").mkdir()
    protocol = schedule("P1")
    pilot = root/"evidence"/"p1"/c.identity(protocol)
    pilot.mkdir(parents=True)
    c.publish(pilot/"protocol.json", protocol)
    archive = root/"evidence"/"registers"
    external = root/"external"
    head = None
    selected = {}
    def at(s):
        return (1704067200+s)*10**9
    with patch.object(c.secrets, "token_hex", side_effect=[c.digest(f"SYNTHETIC-{i}".encode())[:32]
                                                         for i in range(5)]):
        with patch.object(c, "time_ns", side_effect=[at(0), at(22), at(23)]):
            failure(root, condition(protocol, 1, 101, 48))
        for seed in (101, 102):
            for device, k in enumerate((1, 8)):
                timeline = [at(s) for s in (24, 62, 63, 64, 155, 159, 162)]
                if not selected:
                    timeline.insert(0, at(23))
                with patch.object(c, "time_ns", side_effect=timeline):
                    selected[k, seed] = complete(root, condition(protocol, k, seed, 48), device,
                                                 job=str(90901+seed), with_adapter=True)
            key, head = register.capture(head, external, archive)
    external.rename(root/"evidence"/"stage2")
    snapshot, sid = register.resolve(key, head, root/"evidence"/"stage2", archive)
    frozen, records = contract()
    with patch.object(pe, "FROZEN", frozen):
        emit_panel(pilot/"baseline", records, protocol, 200, {}, {})
        for n, (k, seed) in enumerate(pe.CELLS, 1):
            path, run = selected[k, seed]
            path = snapshot/path.relative_to(external)
            reg = c.read(path/"registration.json")
            binding = dict(attempt_id=reg["attempt_id"], cell_id=reg["cell_id"],
                           terminal_id=c.identity(c.read(path/"terminal.json")), register_id=key, snapshot_id=sid)
            emit_panel(pilot/f"k{k}-s{seed}", records, protocol, 200+n*20, binding,
                       c.read(run/"checkpoint-48"/"checkpoint.json"))
        evidence, values = pe.collect(pilot, root/"runs", snapshot, sid, protocol, records, None,
                                      score, str, synthetic=True)
    packet = c.publish(pilot/"p1_evidence.json", evidence)
    c.publish(root/"derived.json", dict(kind="SYNTHETIC", p1=values, p1_evidence=evidence))
    rel = pilot.relative_to(root)
    metadata = dict(kind="SYNTHETIC", protocol_id=c.identity(protocol), register_id=key,
                    snapshot_head=head, p1_evidence_id=packet, s1=dict(evaluation=(rel/"baseline").as_posix()),
                    p1_evals=[(rel/f"k{k}-s{s}").as_posix() for k, s in pe.CELLS])
    c.publish(root/"SYNTHETIC.json", metadata)
    return metadata


if __name__ == "__main__":
    import sys
    print(json.dumps(example(Path(sys.argv[1]))))
