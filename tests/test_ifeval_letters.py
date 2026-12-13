import json
import os
from pathlib import Path
import random
from types import SimpleNamespace

import pytest

from cascade import ifeval_protocol as rule, ifeval_rescore as archive
from cascade.evaluate import strict_scorer
from cascade.twin_eval import validate
from cascade.eval_contract import FROZEN


@pytest.mark.parametrize("override", [dict(formal=True), dict(step=96), dict(twin="Resume-8"),
                                     dict(benchmarks=["ifeval"]), dict(panel_role="full"),
                                     dict(adapter=Path("some-other/checkpoint-16")), dict(seed=100)])
def test_twin_isolation(override):
    names = ["ifeval", "math500"]
    args = SimpleNamespace(twin="Full-1", step=16, formal=False, benchmarks=names,
                           model=Path("source"), limit=None, panel_role=None, stage1_id=None,
                           baseline_summary=None, reuse_panel=None, output_dir=Path("runs/diagnostic-76564-Full-1"),
                           adapter=Path("../v0-7a63719/runs/twins/Full-1/checkpoint-16"), **FROZEN["greedy"])
    vars(args).update(override)
    data = {k: (range(FROZEN["benchmarks"][k]["rows"]), FROZEN["benchmarks"][k]["sha256"])
            for k in names}
    with pytest.raises(ValueError):
        validate(args, args.model, FROZEN, data)


def test_positions_and_deltas():
    for k, c in ((1122, "t"), (1129, "V")):
        proxy = rule._Choice(k)
        assert proxy.choice(list(rule.string.ascii_letters)) == c
        with pytest.raises(ValueError):
            proxy.choice(list(rule.string.ascii_letters))
    old = dict(correct=False, instruction_correct=[True, False])
    new = dict(correct=True, instruction_correct=[True, True])
    for key in [1129, 1]:
        with pytest.raises(ValueError):
            archive.changed(dict(key=key, instruction_ids=[1, 2]), old, new)
    assert archive.changed(dict(key=1122, instruction_ids=[1, 2]), old, new) == [2]


@pytest.mark.skipif(not os.environ.get("CASCADE_EVAL_TEST_ASSETS"), reason="prepared Google checker")
def test_order_and_state(tmp_path, monkeypatch):
    assets = Path(os.environ["CASCADE_EVAL_TEST_ASSETS"]).resolve()
    seal = rule.protocol(assets)
    assert [(d["raw_choice"], d["letter"]) for d in seal["draws"]] == [("t","t"), ("V","v")]
    monkeypatch.delenv("CASCADE_IFEVAL_PROTOCOL_FILE", raising=False)
    with pytest.raises(ValueError, match="frozen e440"):
        rule.require_protocol(assets)
    from instruction_following_eval import instructions
    rows = list(map(json.loads, (assets/"ifeval.jsonl").read_bytes().splitlines()))
    scorer = strict_scorer(assets, "ifeval")
    state = random.getstate()
    for i in [22, 19, 19, 22]:
        row = rows[i]
        pos = rule.TARGETS[row["key"]][1]-1
        assert rule.strict(scorer, row, "vvvvvvtttt")["instruction_correct"][pos]
        assert not rule.strict(scorer, row, "xxx")["instruction_correct"][pos]
        with pytest.raises(RuntimeError):
            with rule.letter_state(row):
                raise RuntimeError()
        assert instructions.random is random and random.getstate() == state
    wrong = dict(rows[19], kwargs=[{}, {}])
    with pytest.raises(ValueError, match="punctuation"):
        with rule.letter_state(wrong):
            pass
    output = tmp_path/"target"
    archive.write_once(output, seal)
    with pytest.raises(FileExistsError):
        archive.write_once(output, {})
    with pytest.raises(ValueError, match="Incomplete Qwen"):
        path = tmp_path/"empty"
        path.touch()
        archive.replay(path, assets, rule.identity(seal), "qwen")
