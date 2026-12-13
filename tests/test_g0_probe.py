"""No device or scheduler is contacted by these probe boundary tests."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hpc import probe_cuda


def mock_torch(monkeypatch, *, count=1, name="NVIDIA A100-SXM4-40GB", gib=40, result=2):
    cuda = Mock()
    cuda.device_count.return_value = count
    cuda.get_device_properties.return_value = SimpleNamespace(name=name, total_memory=gib * 2**30)
    torch = SimpleNamespace(__version__="simulated", cuda=cuda, ones=Mock())
    torch.ones.return_value.add_.return_value.item.return_value = result
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


def test_probe_logs_only_after_result(monkeypatch, capsys):
    torch = mock_torch(monkeypatch)
    probe_cuda.main()
    torch.ones.assert_called_once_with(1, device="cuda:0")
    torch.ones.return_value.add_.return_value.item.assert_called_once_with()
    lines = capsys.readouterr().out.splitlines()
    assert "Python started" in lines[0] and "CUDA device=NVIDIA A100" in lines[1]
    assert "CUDA probe passed" in lines[2]


@pytest.mark.parametrize("device", [{"count": 0}, {"count": 2}, {"name": "other"}, {"gib": 80}])
def test_reject_wrong_device_before_compute(monkeypatch, capsys, device):
    torch = mock_torch(monkeypatch, **device)
    with pytest.raises(RuntimeError):
        probe_cuda.main()
    torch.ones.assert_not_called()
    assert "CUDA probe passed" not in capsys.readouterr().out


def test_device_list_alone_is_not_success(monkeypatch, capsys):
    mock_torch(monkeypatch, result=0)
    with pytest.raises(RuntimeError, match="unexpected value"):
        probe_cuda.main()
    out = capsys.readouterr().out
    assert "CUDA device=" in out and "CUDA probe passed" not in out
