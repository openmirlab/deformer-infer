"""Out-of-memory handling: actionable error, no silent downgrade, session stays usable."""
import pytest
import torch

from deformer_infer import DeFormerOutOfMemoryError, DeFormerSession, download, execution
from deformer_infer.memory import MEASURED_GB, suggestions


def test_suggestions_put_accuracy_preserving_options_first():
    s = suggestions("m", "reference", "fp32")
    assert s.index("profile='exact' (same outputs, about a third of the memory)") < \
        next(i for i, x in enumerate(s) if x.startswith("profile='lowest'"))
    assert not any(x.startswith("profile='lowest'") for x in suggestions("m", "lowest", "bf16"))
    assert ("m", "exact", "bf16") in MEASURED_GB


def test_inference_oom_is_explained_and_session_survives(tiny_checkpoint, mix_44k, monkeypatch):
    with DeFormerSession(checkpoint_path=tiny_checkpoint, device="cpu", precision="fp32") as s:
        real = execution.forward
        monkeypatch.setattr(execution, "forward", lambda *a, **k: (_ for _ in ()).throw(torch.OutOfMemoryError("x")))
        with pytest.raises(DeFormerOutOfMemoryError, match="Try, in order") as info:
            s.infer(*mix_44k)
        assert isinstance(info.value.__cause__, torch.OutOfMemoryError)
        assert "precision='bf16'" in str(info.value) and "device='cpu'" in str(info.value)
        assert s.status == "ready"
        monkeypatch.setattr(execution, "forward", real)
        assert s.infer(*mix_44k).stems                      # no reload needed after the error


def test_load_oom_marks_session_failed(tiny_checkpoint, monkeypatch):
    def boom(*a, **k):
        raise torch.OutOfMemoryError("x")
    monkeypatch.setattr(execution, "prepare", boom)
    s = DeFormerSession(checkpoint_path=tiny_checkpoint, device="cpu")
    with pytest.raises(DeFormerOutOfMemoryError, match="during load"):
        s.load()
    assert s.status == "failed"


@pytest.mark.realweights
def test_real_oom_under_a_memory_cap_then_recovery():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if download.resolve("m").source == "missing":
        pytest.skip("checkpoint m not cached")
    x = torch.randn(2, 6 * 44100) * 0.1
    with DeFormerSession("m", download=False) as s:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(2.0e9 / total)   # below the ~5 GB the exact profile needs
        try:
            with pytest.raises(DeFormerOutOfMemoryError, match="profile='lowest'"):
                s.infer(x, 44100)
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0)
        assert s.status == "ready"
        assert torch.cuda.memory_allocated() < 1.0e9, "window buffers were not freed after the OOM"
        assert len(s.infer(x, 44100, stems=["bass"]).stems) == 1
