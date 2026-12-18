"""Audio input normalization and stem writing: the single I/O boundary of the facade.

Inputs: a file path (decoded with soundfile, rate taken from the file) or a
[channels, samples] / [samples] array or tensor with an explicit sample rate.
Mono and stereo are accepted; the model itself resamples to 44.1 kHz and back.
Outputs: float32 WAV (default, lossless) or 16/24-bit FLAC. Integer formats never
clip silently: a stem whose peak would exceed full scale raises unless the
caller attenuates it with `gain_db`.
Reads: numpy, soundfile, torch, upstream.inference (read_audio, write_audio).
"""
from __future__ import annotations

import typing as tp
from pathlib import Path

import numpy as np
import torch

FORMATS = {  # name -> (extension, soundfile subtype, integer?)
    "wav_float32": (".wav", "FLOAT", False),
    "flac16": (".flac", "PCM_16", True),
    "flac24": (".flac", "PCM_24", True),
}

AudioInput = tp.Union[str, Path, np.ndarray, torch.Tensor]


def load_input(audio: AudioInput, sample_rate: tp.Optional[int] = None) -> tp.Tuple[torch.Tensor, int]:
    """-> ([channels, samples] float32 CPU tensor, sample rate)."""
    if isinstance(audio, (str, Path)):
        from .upstream.inference import read_audio
        path = Path(audio)
        if not path.is_file():
            raise FileNotFoundError(f"audio file not found: {path}")
        wav, sr = read_audio(path)
        if sample_rate is not None and int(sample_rate) != sr:
            raise ValueError(f"sample_rate={sample_rate} conflicts with the file's rate {sr}")
    else:
        if sample_rate is None:
            raise ValueError("sample_rate is required for array/tensor input")
        wav = torch.as_tensor(np.asarray(audio) if isinstance(audio, np.ndarray) else audio)
        wav, sr = wav.detach().to("cpu", torch.float32), int(sample_rate)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
    if wav.ndim != 2 or wav.shape[0] not in (1, 2):
        raise ValueError(f"expected [channels, samples] with 1 or 2 channels, got shape {tuple(wav.shape)}")
    if wav.shape[1] == 0:
        raise ValueError("audio is empty")
    if sr <= 0:
        raise ValueError(f"invalid sample rate {sr}")
    if not torch.isfinite(wav).all():
        raise ValueError("audio contains NaN or infinite samples")
    return wav.contiguous(), sr


def check_format(fmt: str) -> None:
    if fmt not in FORMATS:
        raise ValueError(f"format={fmt!r}; choose one of {sorted(FORMATS)}")


def write_stem(path: tp.Union[str, Path], wav: torch.Tensor, sample_rate: int, fmt: str = "wav_float32",
               gain_db: float = 0.0) -> Path:
    """Write one stem [C, N]; `path` gets the format's extension. Returns the written path."""
    from .upstream.inference import write_audio
    check_format(fmt)
    ext, subtype, integer = FORMATS[fmt]
    out = Path(path).with_suffix(ext)
    sig = wav.detach().float().cpu()
    if gain_db:
        sig = sig * (10.0 ** (gain_db / 20.0))
    if integer:
        peak = float(sig.abs().max())
        if peak > 1.0:
            raise ValueError(f"{out.name}: peak {peak:.3f} exceeds full scale for {fmt}; "
                             f"use gain_db <= {-20 * np.log10(peak):.2f} or format='wav_float32'")
    write_audio(out, sig, sample_rate, subtype=subtype)
    return out
