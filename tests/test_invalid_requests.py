"""Invalid requests fail before any model work (sentinel on the forward pass and loader)."""
import pytest
import torch

import deformer_infer.upstream.inference as up_inf
from deformer_infer import DeFormerSession, execution, separate


@pytest.fixture
def sentinel(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("model work started for an invalid request")
    monkeypatch.setattr(execution, "forward", boom)
    monkeypatch.setattr(up_inf, "load_model", boom)


@pytest.mark.parametrize("kwargs, match", [
    (dict(profile="fast"), "profile"), (dict(precision="fp16"), "precision"),
    (dict(overlap=1.0), "overlap"), (dict(model="xl"), "unknown model"), (dict(stems=["guitar"]), "unknown stems"),
])
def test_rejected_before_load(sentinel, kwargs, match, tiny_checkpoint):
    ck = {} if "model" in kwargs else dict(checkpoint_path=tiny_checkpoint)
    with pytest.raises(ValueError, match=match):
        separate(torch.zeros(2, 100), 44100, device="cpu", **ck, **kwargs)


def test_bad_audio_rejected_before_forward(tiny_checkpoint, monkeypatch):
    with DeFormerSession(checkpoint_path=tiny_checkpoint, device="cpu") as s:
        monkeypatch.setattr(execution, "forward", lambda *a, **k: pytest.fail("forward ran"))
        with pytest.raises(ValueError):
            s.infer(torch.zeros(3, 100), 44100)
        with pytest.raises(ValueError, match="sample_rate"):
            s.infer(torch.zeros(2, 100))
