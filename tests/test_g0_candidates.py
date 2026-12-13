from datetime import datetime

import pytest

from hpc import g0_candidates as scope


def test_snapshot_requires_real_stable_current_nodes_and_excludes_all_failed_hosts():
    now = datetime.fromisoformat("2026-12-12T07:10:00")
    base = dict(State="ALLOCATED+CLOUD", BootTime="2026-12-12T07:01:00",
                SlurmdStartTime="2026-12-12T07:01:20", Partitions=scope.PART, Gres="gpu:a100:1")
    nodes = {n: base.copy() for n in scope.POOL}
    info = {n: "alloc" for n in nodes}
    run = {f"b-19-{i}": ["2026-12-12T07:02:00", "2026-12-12T08:00:00"] for i in range(1, 11)}
    nodes["b-19-2"]["State"] = "ALLOCATED+CLOUD+NOT_RESPONDING+POWERING_UP"
    nodes["b-19-3"]["State"] = "IDLE+CLOUD+POWERING_DOWN"
    info["b-19-4"] = "alloc#"
    run["b-19-5"][0] = "2026-12-12T07:09:00"
    nodes["b-19-6"]["BootTime"] = "Unknown"
    nodes["b-19-7"]["Gres"] = "gpu:other:1"
    nodes["b-19-8"]["State"] = "IDLE+CLOUD+DRAIN"
    nodes["b-19-9"]["State"] = "IDLE+CLOUD+POWERED_DOWN"
    nodes["b-19-11"]["State"] = "IDLE+CLOUD"
    info["b-19-11"] = "idle"
    eligible, gaps, rejected = scope.choose(nodes, info, run, {"b-19-10"}, now)
    assert eligible == {"b-19-1": "2026-12-12T08:00:00", "b-19-11": "idle"}
    assert sum(rejected.values()) == 398 and 40 in gaps
    assert scope.hostlist(scope.POOL - eligible.keys()) == "b-19-[2-10,12-400]"
    info.pop("b-19-11")
    with pytest.raises(ValueError, match="roster"):
        scope.choose(nodes, info, run, set(), now)
