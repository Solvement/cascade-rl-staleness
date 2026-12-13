import json
from pathlib import Path

import pytest

from cascade.provenance import adapter_id, checkpoint_record, execution

SPEC = {"stage": "I1", "k": 8, "seed": 3, "model_id": "a" * 64, "data_sha256": "b" * 64}


@pytest.mark.parametrize("error,status", [(ValueError, "crashed"), (FloatingPointError, "nonfinite")])
def test_terminal_status_and_resume(tmp_path, error, status):
    path = tmp_path / "execution.json"
    with pytest.raises(error):
        with execution(tmp_path, SPEC, 144, None):
            assert json.loads(path.read_text())["status"] == "incomplete"
            raise error("interrupted")
    assert json.loads(path.read_text())["status"] == status
    checkpoint = tmp_path / "checkpoint-16"
    checkpoint.mkdir()
    (checkpoint / "adapter_config.json").write_text("{}")
    (checkpoint / "adapter_model.safetensors").write_bytes(b"test")
    info = checkpoint_record(checkpoint, 16, SPEC)
    with execution(tmp_path, SPEC, 144, checkpoint):
        assert info["step"] == 16
        assert info["adapter_id"] == adapter_id(checkpoint)
        assert info["model_id"] == SPEC["model_id"]
    terminal = json.loads(path.read_text())
    assert terminal["status"] == "complete"
    assert terminal["resume"] == info["adapter"]
    assert Path(terminal["adapter_root"]) == tmp_path.resolve()
    events = list(map(json.loads, (tmp_path / "events.jsonl").read_text().splitlines()))
    assert [event["status"] for event in events] == ["incomplete", status, "incomplete", "complete"]
