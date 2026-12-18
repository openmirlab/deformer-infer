"""Lifecycle contract: load once, ready-only infer, release/reload, terminal close, failed loads."""
import pytest
import torch

import deformer_infer.upstream.inference as up_inf
from deformer_infer import DeFormerSession, separate


def _counting_loader(monkeypatch):
    calls = []
    real = up_inf.load_model
    monkeypatch.setattr(up_inf, "load_model", lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def test_lifecycle_and_no_reload(tiny_checkpoint, mix_44k, monkeypatch):
    calls = _counting_loader(monkeypatch)
    s = DeFormerSession(checkpoint_path=tiny_checkpoint, device="cpu")
    assert s.status == "new"
    with pytest.raises(RuntimeError, match="load"):
        s.infer(*mix_44k)
    s.load().load()
    assert s.status == "ready" and len(calls) == 1
    r1 = s.infer(*mix_44k)
    r2 = s.infer(*mix_44k)
    assert len(calls) == 1, "a second infer() must not rebuild the model"
    assert all(torch.equal(r1.stems[k], r2.stems[k]) for k in r1.stems)
    s.release()
    assert s.status == "released" and s.cache_info()["loaded"] is False
    s.load()
    assert len(calls) == 2
    s.close()
    s.close()
    assert s.status == "closed"
    with pytest.raises(RuntimeError, match="closed"):
        s.load()


def test_failed_load_stays_failed(tmp_path):
    s = DeFormerSession(checkpoint_path=tmp_path / "missing.pt", device="cpu")
    with pytest.raises(FileNotFoundError):
        s.load()
    assert s.status == "failed"
    with pytest.raises(RuntimeError, match="failed"):
        s.infer(torch.zeros(2, 100), 44100)


def test_context_manager_and_one_shot_agree(tiny_checkpoint, mix_44k):
    with DeFormerSession(checkpoint_path=tiny_checkpoint, device="cpu") as s:
        a = s.infer(*mix_44k, stems=["vocals", "drums"])
    assert s.status == "closed"
    b = separate(*mix_44k, checkpoint_path=tiny_checkpoint, device="cpu", stems=["drums", "vocals"])
    assert list(a.stems) == list(b.stems) == ["drums", "vocals"]   # upstream slot order
    assert all(torch.equal(a.stems[k], b.stems[k]) for k in a.stems)
    assert b.execution["precision"] == "fp32"                       # CPU runs fp32, as upstream


def test_cache_info_is_side_effect_free(tmp_path):
    s = DeFormerSession("s", cache_dir=tmp_path / "c", device="cpu")
    info = s.cache_info()
    assert info["status"] == "new" and info["filename"] == "deformer_s.pt"
    assert not (tmp_path / "c").exists()
