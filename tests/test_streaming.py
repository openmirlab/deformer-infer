"""Streaming overlap-add must equal upstream Separator.separate bit for bit.

Uses the tiny random-weight checkpoint on CPU and the real upstream Separator, over
the edge cases that decide correctness: shorter than one window, exactly one window,
lengths on and off the hop grid (the flush last window), mono input, resampled input
and a stem subset. The chunked resampler is pinned against torchaudio directly.
Reads: torch, torchaudio, deformer_infer (streaming, session, upstream).
"""
import contextlib
import random

import pytest
import torch
import torchaudio

from deformer_infer import streaming
from deformer_infer.session import DeFormerSession
from deformer_infer.upstream.model import SLOT_NAMES


@pytest.mark.parametrize("orig,new", [(44100, 48000), (44100, 22050), (44100, 32000), (44100, 96000)])
def test_chunked_resampler_matches_torchaudio(orig, new):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 44100 * 3 + 17, generator=g) * 0.3
    expected = torchaudio.functional.resample(x, orig, new)
    r = streaming.ChunkedResampler(orig, new, channels=2)
    rng = random.Random(1)
    parts, i = [], 0
    while i < x.shape[-1]:
        step = rng.choice([1, 5, 999, 4410, 30000])
        parts.append(r.push(x[:, i:i + step]))
        i += step
    parts.append(r.finish())
    got = torch.cat(parts, -1)
    assert got.shape[-1] >= expected.shape[-1]
    assert torch.equal(got[..., :expected.shape[-1]], expected)


def _session(ckpt):
    return DeFormerSession("custom", device="cpu", precision="fp32", checkpoint_path=ckpt).load()


def _streamed(separator, wav, sr, names):
    blocks = []
    n = streaming.stream_separate(separator, wav, sr, names, blocks.append)
    out = {k: torch.cat([b[k] for b in blocks], -1) for k in names}
    assert all(v.shape[-1] == n for v in out.values())
    return out


def _case(length, channels=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(channels, length, generator=g) * 0.2
    x[..., length * 3 // 4:] = 0          # genuine silence in the padded tail
    return x


@pytest.mark.parametrize("length_s,sr,channels,subset", [
    (2.5, 44100, 2, None),          # shorter than one window: zero-padded
    (4.0, 44100, 2, None),          # exactly one window
    (8.0, 44100, 2, None),          # on the hop grid
    (9.37, 44100, 2, None),         # off the grid: flush last window
    (9.37, 44100, 1, None),         # mono duplicated to stereo
    (7.3, 48000, 2, None),          # resampled in and back
    (5.1, 22050, 2, None),
    (9.37, 44100, 2, ["vocals", "bass"]),
])
def test_stream_separate_equals_upstream(tiny_checkpoint, length_s, sr, channels, subset):
    session = _session(tiny_checkpoint)
    sep = session._separator
    names = subset or list(SLOT_NAMES)
    wav = _case(int(length_s * sr), channels)
    with torch.inference_mode(), pytest.warns(UserWarning) if channels == 1 else contextlib.nullcontext():
        expected = sep.separate(wav, sr, stems=names)
    with torch.inference_mode(), pytest.warns(UserWarning) if channels == 1 else contextlib.nullcontext():
        got = _streamed(sep, wav, sr, names)
    assert list(got) == list(expected)
    for name in names:
        assert got[name].shape == expected[name].shape == (2, wav.shape[-1])
        assert torch.equal(got[name], expected[name]), name
        assert expected[name].abs().max() > 1e-4   # non-trivial output


def _read(path):
    import soundfile as sf
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


@pytest.mark.parametrize("sr,fmt,gain_db,subset", [
    (44100, "wav_float32", 0.0, None),
    (48000, "wav_float32", 0.0, ["vocals", "drums"]),
    (44100, "flac24", -12.0, None),
    (44100, "flac16", -12.0, ["bass"]),
])
def test_files_equal_infer_then_save(tiny_checkpoint, tmp_path, sr, fmt, gain_db, subset):
    session = _session(tiny_checkpoint)
    wav = _case(int(6.3 * sr))
    saved = session.infer(wav, sr, stems=subset).save(tmp_path / "saved", fmt=fmt, gain_db=gain_db)
    streamed = session.separate_to_files(wav, tmp_path / "streamed", sample_rate=sr, stems=subset,
                                         fmt=fmt, gain_db=gain_db)
    assert list(streamed.paths) == list(saved)
    assert streamed.execution["decoded_stems"] == list(saved)
    for name, path in saved.items():
        a, sr_a = _read(path)
        b, sr_b = _read(streamed.paths[name])
        assert sr_a == sr_b == sr and a.shape == b.shape == (2, wav.shape[-1])
        assert torch.equal(a, b), name


def test_clipping_flac_removes_partial_files(tiny_checkpoint, tmp_path):
    session = _session(tiny_checkpoint)
    wav = _case(int(6.3 * 44100)) * 200    # far beyond full scale after separation
    with pytest.raises(ValueError, match="exceeds full scale"):
        session.infer(wav, 44100).save(tmp_path / "saved", fmt="flac16")
    with pytest.raises(ValueError, match="exceeds full scale"):
        session.separate_to_files(wav, tmp_path / "streamed", sample_rate=44100, fmt="flac16")
    assert not list((tmp_path / "streamed").glob("*"))
    assert session.status == "ready"


def test_separate_to_files_requires_ready_session(tiny_checkpoint, tmp_path):
    session = DeFormerSession("custom", device="cpu", precision="fp32", checkpoint_path=tiny_checkpoint)
    with pytest.raises(RuntimeError, match="call load"):
        session.separate_to_files(_case(44100), tmp_path, sample_rate=44100)
    assert not (tmp_path / "vocals.wav").exists()
