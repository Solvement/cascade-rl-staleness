"""Optional local contract test against the archived analysis tests at 68bf0b7."""
import json
import os

import pytest

from cascade.protocol import freeze_balanced


@pytest.mark.skipif(not os.getenv("CASCADE_ANALYSIS_ROOT"), reason="requires the analysis fixture source")
@pytest.mark.parametrize("stage,k,seed", [("I1", k, s) for k in (2, 4) for s in (4, 5)]
                         + [("R", 8, 1), ("R", 8, 2)])
def test_synthetic_balanced_exchange(monkeypatch, stage, k, seed):
    monkeypatch.syspath_prepend(os.environ["CASCADE_ANALYSIS_ROOT"])
    from analysis.test_formal import SyntheticFormal, convert, lines, read, write
    from analysis.report import analyze
    # Exercise the formal reader in an isolated disposable fixture. Publish no scores.
    fake = SyntheticFormal()
    try:
        fake.setUp()
        base, config, _ = fake.balanced_case(stage, k, seed)
        spec = json.loads(fake.path.read_bytes())
        old = json.loads((fake.root / "frozen.json").read_bytes())
        path = fake.root / "SYNTHETIC-protocol.json"
        digest = freeze_balanced(path, synthetic=True, **{key: old[key] for key in
            ("stage1_id", "batch", "shared_lr", "budget_ok", "if_cadence", "p1")})
        frozen = json.loads(path.read_bytes())["frozen_at_ns"]
        spec["plan"]["frozen_at_ns"] = frozen
        spec.update(protocol=path.name, protocol_id=digest)
        write(fake.path, spec)
        write(base / "run.json", dict(config, protocol_id=digest))
        events = [json.loads(line) for line in (base / "events.jsonl").read_text().splitlines()]
        for event in events:
            event["started_ns"] = frozen + 1
            if "ended_ns" in event:
                event["ended_ns"] = frozen + 2
        lines(base / "events.jsonl", events)
        write(base / "execution.json", events[-1])
        doc = convert(fake.path)
        assert doc["protocol_id"] == digest and len(doc["missing_arms"]) == 23
        assert read(doc)[stage, k, seed]["failed"]
        assert len(analyze(doc)["I1"]["planned_ids"]) == 20
    finally:
        fake.doCleanups()
