"""Input normalization and stem writers."""
import numpy as np
import pytest
import soundfile as sf
import torch

from deformer_infer import audio


def test_array_needs_rate_and_shapes():
    with pytest.raises(ValueError, match="sample_rate"):
        audio.load_input(np.zeros((2, 10), np.float32))
    wav, sr = audio.load_input(np.zeros(10, np.float32), 48000)
    assert wav.shape == (1, 10) and sr == 48000 and wav.dtype == torch.float32
    for bad in [np.zeros((3, 10)), np.zeros((2, 0)), np.zeros((2, 2, 2))]:
        with pytest.raises(ValueError):
            audio.load_input(bad, 44100)
    with pytest.raises(ValueError, match="NaN"):
        audio.load_input(np.full((2, 4), np.nan), 44100)


def test_file_rate_conflict(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, np.zeros((100, 2), np.float32), 48000)
    wav, sr = audio.load_input(p)
    assert sr == 48000 and wav.shape == (2, 100)
    with pytest.raises(ValueError, match="conflicts"):
        audio.load_input(p, 44100)
    with pytest.raises(FileNotFoundError):
        audio.load_input(tmp_path / "missing.wav")


def test_writers_and_headroom(tmp_path):
    loud = torch.full((2, 100), 1.5)
    out = audio.write_stem(tmp_path / "x", loud, 44100, "wav_float32")
    assert out.suffix == ".wav" and np.allclose(sf.read(out)[0], 1.5)
    with pytest.raises(ValueError, match="gain_db"):
        audio.write_stem(tmp_path / "y", loud, 44100, "flac16")
    out = audio.write_stem(tmp_path / "y", loud, 44100, "flac24", gain_db=-6.0)
    data, sr = sf.read(out)
    assert out.suffix == ".flac" and sr == 44100 and abs(data.max() - 1.5 * 10 ** (-6 / 20)) < 1e-4
    with pytest.raises(ValueError, match="format"):
        audio.check_format("mp3")
