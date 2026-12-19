"""Audio input normalization and stem writing: the single I/O boundary of the facade.

Inputs: a file path (decoded with soundfile, rate taken from the file) or a
[channels, samples] / [samples] array or tensor with an explicit sample rate.
Mono and stereo are accepted; the model itself resamples to 44.1 kHz and back.
Outputs: float32 WAV (default, lossless) or 16/24-bit FLAC, written whole
(`write_stem`) or block by block (`StemFileWriter`, for streaming). Integer formats
never clip silently: a stem whose peak would exceed full scale raises unless the
caller attenuates it with `gain_db`; the streaming writer checks each block and
removes its partial files before raising.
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


def _gain(sig: torch.Tensor, gain_db: float) -> torch.Tensor:
    return sig * (10.0 ** (gain_db / 20.0)) if gain_db else sig


def _clip_error(name: str, fmt: str, peak: float) -> ValueError:
    return ValueError(f"{name}: peak {peak:.3f} exceeds full scale for {fmt}; "
                      f"use gain_db <= {-20 * np.log10(peak):.2f} or format='wav_float32'")


def write_stem(path: tp.Union[str, Path], wav: torch.Tensor, sample_rate: int, fmt: str = "wav_float32",
               gain_db: float = 0.0) -> Path:
    """Write one stem [C, N]; `path` gets the format's extension. Returns the written path."""
    from .upstream.inference import write_audio
    check_format(fmt)
    ext, subtype, integer = FORMATS[fmt]
    out = Path(path).with_suffix(ext)
    sig = _gain(wav.detach().float().cpu(), gain_db)
    if integer:
        peak = float(sig.abs().max())
        if peak > 1.0:
            raise _clip_error(out.name, fmt, peak)
    write_audio(out, sig, sample_rate, subtype=subtype)
    return out


class StemFileWriter:
    """Writes several stems block by block; the files equal `write_stem` of the whole stems.

    Each block goes through the same float32 conversion and soundfile subtype as
    upstream `write_audio`. For integer formats a block whose peak exceeds full scale
    stops the run: every file this writer created is removed and the same error as
    `write_stem` is raised (its suggested gain covers the peak seen so far, so a later
    louder passage can still exceed it). Use as a context manager; an exception also
    removes the partial files."""

    def __init__(self, paths: tp.Dict[str, Path], sample_rate: int, channels: int,
                 fmt: str = "wav_float32", gain_db: float = 0.0):
        import soundfile as sf
        check_format(fmt)
        ext, subtype, self._integer = FORMATS[fmt]
        self.fmt, self.gain_db = fmt, gain_db
        self.paths = {k: Path(p).with_suffix(ext) for k, p in paths.items()}
        self._files: tp.Dict[str, tp.Any] = {}
        self._peak = 0.0
        try:
            for k, p in self.paths.items():
                p.parent.mkdir(parents=True, exist_ok=True)
                self._files[k] = sf.SoundFile(str(p), "w", int(sample_rate), channels, subtype=subtype)
        except BaseException:
            self.abort()
            raise

    def write(self, blocks: tp.Dict[str, torch.Tensor]) -> None:
        sigs = {k: _gain(v.detach().float().cpu(), self.gain_db) for k, v in blocks.items()}
        if self._integer:
            for k, sig in sigs.items():
                if sig.numel():
                    self._peak = max(self._peak, float(sig.abs().max()))
                    if self._peak > 1.0:
                        self.abort()
                        raise _clip_error(self.paths[k].name, self.fmt, self._peak)
        for k, sig in sigs.items():
            self._files[k].write(sig.numpy().T)

    def close(self) -> tp.Dict[str, Path]:
        for f in self._files.values():
            f.close()
        return dict(self.paths)

    def abort(self) -> None:
        for f in self._files.values():
            if not f.closed:
                f.close()
        for p in self.paths.values():
            p.unlink(missing_ok=True)
        self._files = {}

    def __enter__(self) -> "StemFileWriter":
        return self

    def __exit__(self, exc_type, *exc) -> None:
        if exc_type is not None:
            self.abort()
