"""Synthetic engineering/analysis exchange. No model or scheduler is invoked."""
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

from cascade.provenance import QWEN, content_id, file_sha256
from cascade.s1_source import terminal, verify_source

DOCS = Path(__file__).resolve().parents[1]/"docs"/"g0"


def exchange(factory, n):
    """Normalize only disposable fixture paths. Real evidence is byte-for-byte immutable."""
    model_id = sha256(b"synthetic model").hexdigest()
    binding = factory(model_id, restarts=n)
    run = Path(os.environ["CASCADE_S1_RUN"])
    files = {}
    for f in [run/"run.json", run/"execution.json", run/"events.jsonl", run/"s1-terminal.sacct",
              *sorted((run/"checkpoint-96").iterdir())]:
        text = f.read_text()
        for old in (run/"checkpoint-96", run):
            text = text.replace(json.dumps(str(old.resolve()))[1:-1],
                                "/fixture/runs/SYNTHETIC-S1"+("/checkpoint-96" if old != run else ""))
        files[f.relative_to(run).as_posix()] = text
    log = (run.parent.parent/"logs"/"987654321.out").read_text()
    hashes = {k: sha256(v.encode()).hexdigest() for k, v in files.items()}
    source = binding["s1_source"]
    source.update(execution_sha256=hashes["execution.json"], sacct_sha256=hashes["s1-terminal.sacct"],
                  checkpoint_sha256=content_id({Path(k).name:v for k,v in hashes.items()
                                                if k.startswith("checkpoint-96/")}),
                  log_sha256=sha256(log.encode()).hexdigest())
    binding.update(s1_source_id=content_id(source), model_id=model_id, source_id=content_id(QWEN["sha256"]),
                   merged_to_reload_max_abs=0, repeat_max_abs=0)
    return dict(kind="SYNTHETIC", files=files, log=log, merge=binding, expected_id=content_id(source))


@pytest.mark.parametrize("n", [0, 3])
def test_exchange(s1_run, n):
    example = exchange(s1_run, n)
    assert json.loads((DOCS/"SYNTHETIC-e362.json").read_bytes())[str(n)] == example
    assert example["files"]["s1-terminal.sacct"].count("REQUEUED") == n
    assert "fixture" in example["files"]["execution.json"]


def test_real_failed_parent_never_promotes():
    path = DOCS/"76343-terminal.psv"
    assert file_sha256(path) == "61d9282cfcd406f621bf43d2b5af6b7db6bc6fda1aa368552d91bb550f4bacbd"
    with pytest.raises(ValueError, match="completed parent"):
        terminal(path.read_text(), "76343", 1, 2, 3)


@pytest.mark.skipif(not os.getenv("CASCADE_ANALYSIS_ROOT"), reason="requires archived c0f551f")
def test_archived_consumer(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(os.environ["CASCADE_ANALYSIS_ROOT"])
    from analysis.s1 import S1Files, verify_source as consume, check_allocations
    for n, data in json.loads((DOCS/"SYNTHETIC-e362.json").read_bytes()).items():
        folder = tmp_path/n
        root = folder/"candidate"
        run = root/"SYNTHETIC-S1"
        for name, contents in data["files"].items():
            (run/name).parent.mkdir(parents=True, exist_ok=True)
            (run/name).write_bytes(contents.encode())
        log = root/"987654321.out"
        log.write_bytes(data["log"].encode())
        pin = folder/"expected"
        pin.write_bytes(data["expected_id"].encode())
        files = S1Files(pin, run, run/"s1-terminal.sacct", log, root)
        consume(data["merge"], files, [root])
        raw = files.sacct.read_bytes()
        altered = raw.replace(b".batch|90|", b".batch||").replace(b".extern|90|", b".extern||")
        for delay in (b"23", b"23.000001"):
            rows = altered.splitlines()
            rows[-2] = rows[-2][:-2]+delay
            sample = b"\n".join(rows)+b"\n"
            for func in (lambda: check_allocations(sample, "987654321", int(n)),
                         lambda: terminal(sample.decode(), "987654321", 10**10, 2*10**10, int(n))):
                if delay == b"23":
                    func()
                else:
                    with pytest.raises(ValueError):
                        func()
    with pytest.raises(ValueError):
        check_allocations((DOCS/"76343-terminal.psv").read_bytes(), "76343", 3)


@pytest.mark.parametrize("case", ["batch","parent","extra","changed_db","after_batch","missing","extern",
                                  "start","duplicate","count","earlier_batch","trailing","overlap"])
def test_accounting(s1_run, case):
    p = s1_run(restarts=3)
    rows = (p.parent/"s1-terminal.sacct").read_text().splitlines()
    if case == "batch":
        rows[4] = rows[4].replace("0:0|","1:0|")
    elif case == "parent":
        rows[3] = rows[3].replace("COMPLETED","FAILED")
    elif case == "extra":
        rows.append(rows[0].replace("987654321","12345"))
    elif case == "changed_db":
        rows[4] = rows[4].replace("|90|","|91|")
    elif case == "after_batch":
        rows[0] = rows[0].replace("00:00:00","00:00:30").replace("00:00:01","00:00:31")
    elif case == "missing":
        rows.pop(4)
    elif case == "extern":
        rows[5] = rows[5].replace("COMPLETED","FAILED")
    elif case == "start":
        rows[4] = rows[4].replace("00:00:07","00:00:12")
    elif case == "duplicate":
        rows.append(rows[4])
    elif case == "earlier_batch":
        rows.append(rows[4].replace("|90|","|80|"))
    elif case == "trailing":
        rows[4] += "|extra"
    elif case == "overlap":
        rows[0] = rows[0].replace("00:00:01","00:00:03")
    with pytest.raises(ValueError):
        terminal("\n".join(rows), "987654321", 10**10, 2*10**10, 0 if case == "count" else 3)


@pytest.mark.parametrize("case", ["missing","flag","scalar","source","files","copied","wrong_pin",
                                  "failed_log","failed_id","checkpoint","process","rename","restarts"])
def test_source_gate(tmp_path, s1_run, monkeypatch, case):
    model = tmp_path/"merged"
    model.mkdir()
    m = s1_run("a"*64, restarts=3)
    m["model_id"] = "a"*64
    assert verify_source(m, model) == m["s1_source_id"]
    run = Path(os.environ["CASCADE_S1_RUN"])
    pin = Path(os.environ["CASCADE_S1_SOURCE_ID_FILE"])
    log = run.parent.parent/"logs"/"987654321.out"
    if case == "missing":
        del m["diagnostic_only"]
    elif case == "flag":
        m["diagnostic_only"] = True
    elif case == "scalar":
        m["diagnostic_only"] = 0
    elif case == "source":
        m["s1_source"]["run_name"] = "other"
        m["s1_source_id"] = content_id(m["s1_source"])
    elif case == "files":
        (run/"s1-terminal.sacct").unlink()
    elif case == "copied":
        monkeypatch.setenv("CASCADE_S1_SOURCE_ID_FILE",str(pin.rename(model/"inside")))
    elif case == "wrong_pin":
        pin.write_text("0"*64)
    elif case == "failed_log":
        log.write_text(log.read_text()+"SIGABRT")
    elif case == "failed_id":
        (run/"execution.json").write_text((run/"execution.json").read_text().replace("987654321","76343"))
    elif case == "checkpoint":
        (run/"checkpoint-96"/"optimizer.pt").write_bytes(b"changed")
    elif case == "process":
        (run/"execution.json").write_text((run/"execution.json").read_text().replace("complete","crashed"))
    elif case == "rename":
        monkeypatch.setenv("CASCADE_S1_RUN", str(run.rename(run.parent/"renamed")))
    elif case == "restarts":
        log.write_text(log.read_text().replace("restarts=3","restarts=2"))
    with pytest.raises(ValueError):
        verify_source(m, model)
