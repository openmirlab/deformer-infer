"""Device strings: auto resolves, explicit choices are honoured or fail, mps is refused."""
import pytest
import torch

from deformer_infer.device import resolve_device


def test_auto_and_none():
    want = "cuda" if torch.cuda.is_available() else "cpu"
    assert resolve_device("auto").type == want and resolve_device(None).type == want


def test_cpu():
    assert resolve_device("cpu") == torch.device("cpu")


def test_mps_refused():
    with pytest.raises(ValueError, match="mps"):
        resolve_device("mps")


def test_explicit_cuda_never_downgraded(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device("cuda")


def test_bad_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match="only 1"):
        resolve_device("cuda:3")


def test_unknown():
    with pytest.raises((ValueError, RuntimeError)):
        resolve_device("tpu")
