"""Local, synthetic source evidence. No scheduler access."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture
def analysis_exchange():
    """Optional independent checkout. It can use its own Python/SciPy environment."""
    def consume(kind, path, source_id):
        root = os.environ.get("CASCADE_ANALYSIS_ROOT")
        if root:
            subprocess.run([os.environ.get("CASCADE_ANALYSIS_PYTHON", sys.executable), "-B",
                            str(Path(__file__).with_name("consumer_contract.py")),
                            root, kind, str(path), source_id], check=True)
    return consume


@pytest.fixture
def s1_run(tmp_path, monkeypatch):
    from cascade.provenance import QWEN, checkpoint_record, content_id, file_sha256
    from cascade.s1_source import seal

    def make(model_id=None, checkpoint=None, restarts=0):
        run = tmp_path/"simulated"/"runs"/"SYNTHETIC-S1"
        p = run/"checkpoint-96"
        p.mkdir(parents=True, exist_ok=True)
        if checkpoint:
            for path in Path(checkpoint).iterdir():
                if path.is_file():
                    (p/path.name).write_bytes(path.read_bytes())
        else:
            (p/"adapter_config.json").write_text('{"r":64}')
            (p/"adapter_model.safetensors").write_bytes(b"fixture")
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "cascade_rollout.pt"):
            (p/name).write_bytes(b"synthetic")
        def write(path, obj):
            path.write_text(json.dumps(obj))
        fixed = dict(stage="S1", seed=100, k=1, model_id=content_id(QWEN["sha256"]),
                     data_sha256="514ba66be50175e3e63adfea2004ff1955628c3d3df4fe6f60dd6f71b42ecb02")
        spec = dict(fixed, batch=8, microbatch=2, domain="if", beta=0.0, full=False, repeat=False,
                    length=2048, learning_rate=1e-5, warmup_steps=10, model_sha256=QWEN["sha256"])
        write(run/"run.json", spec)
        write(p/"checkpoint.json", checkpoint_record(p, 96, spec))
        write(p/"trainer_state.json", dict(max_steps=96, global_step=96))
        event = dict(fixed, schema="cascade-execution-v2.1", status="incomplete",
                     job_id="987654321", adapter_root=str(run.resolve()),
                     steps=96, started_ns=10000000000, resume=None)
        done = dict(event, status="complete", ended_ns=20000000000)
        write(run/"execution.json", done)
        (run/"events.jsonl").write_text(json.dumps(event)+"\n"+json.dumps(done)+"\n")
        logs = run.parent.parent/"logs"
        logs.mkdir()
        (logs/"987654321.out").write_bytes((
            f"Job 987654321 SYNTHETIC-S1 node=mock restarts={restarts} date\n"
            "Closed 2 vLLM V0 pools with zero outstanding blocks\n").encode())
        prefix = "".join(f"987654321|{80+i}|REQUEUED|0:0|1970-01-01T00:00:0{2*i}|1970-01-01T00:00:0{2*i+1}\n"
                         for i in range(restarts))
        (run/"s1-terminal.sacct").write_bytes((prefix+"".join(
            "987654321"+suffix+"|90|COMPLETED|0:0|1970-01-01T00:00:07|1970-01-01T00:00:21\n"
            for suffix in ("", ".batch", ".extern"))).encode())
        monkeypatch.setenv("CASCADE_S1_RUN", str(run))
        if model_id:
            source = seal(run, model_id)
            monkeypatch.setenv("CASCADE_S1_SOURCE_ID", content_id(source))
            anchor = tmp_path/"independent.txt"
            anchor.write_text(content_id(source))
            monkeypatch.setenv("CASCADE_S1_SOURCE_ID_FILE", str(anchor))
            return dict(s1_source=source, s1_source_id=content_id(source), diagnostic_only=False,
                        adapter_sha256=file_sha256(p/"adapter_model.safetensors"))
        return p
    return make
