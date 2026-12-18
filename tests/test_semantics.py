"""Result declaration and its coordinate claims, checked against real behaviour."""
import json

import torch

from deformer_infer import STEMS, DeFormerSession, semantics


def test_declaration_is_static_and_serializable():
    d = semantics()
    json.dumps(d)
    assert d["stems"]["names"] == list(STEMS)
    assert set(d["profiles"]) == {"exact", "lowest", "reference"}
    d["stems"]["names"].clear()
    assert semantics()["stems"]["names"] == list(STEMS), "callers must get a copy"


def test_length_rate_channels_and_alignment(tiny_checkpoint, monkeypatch):
    """Coordinate chain only (resample, mono duplication, overlap-add, trim): the model is
    replaced by one that copies the mixture into every stem, so any offset is the pipeline's."""
    from deformer_infer import execution
    monkeypatch.setattr(execution, "forward",
                        lambda model, mix, **k: mix.unsqueeze(1).expand(-1, model.n_slots, -1, -1).clone())
    sr, n = 48000, int(5.3 * 48000)
    x = torch.zeros(1, n)
    x[0, 3 * sr] = 1.0
    with DeFormerSession(checkpoint_path=tiny_checkpoint, device="cpu") as s:
        r = s.infer(x, sr)
        assert r.sample_rate == sr
        for stem in r.stems.values():
            assert stem.shape == (2, n)                    # stereo, input length, input rate
        assert int(r.stems["vocals"][0].abs().argmax()) == 3 * sr
        assert torch.equal(r.stems["vocals"][0], r.stems["vocals"][1])   # mono duplicated
        # negative control: shifting the input moves the output by exactly the same amount
        shift = 12345
        r2 = s.infer(torch.roll(x, shift, dims=1), sr)
        assert int(r2.stems["vocals"][0].abs().argmax()) == 3 * sr + shift
        # 44.1 kHz input skips resampling, so the pipeline must reproduce the input exactly
        y = torch.randn(2, int(4.5 * 44100)) * 0.1
        r3 = s.infer(y, 44100)
        assert torch.allclose(r3.stems["drums"], y, atol=1e-6)
