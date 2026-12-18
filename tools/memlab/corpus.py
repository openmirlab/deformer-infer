"""Evaluation inputs: local songs plus synthetic edge cases, cut into model windows.

Songs are private local files (never committed); their paths come from
MEMLAB_SONGS (name=path,...), which is required. Inputs are brought to the
model format exactly as upstream `Separator.separate` does (float32, stereo,
resampled to 44.1 kHz) and windowed with upstream `_window_starts`.
Reads: soundfile, torch, torchaudio, upstream Separator.
"""
from __future__ import annotations

import os
import typing as tp
from pathlib import Path

import numpy as np
import torch

DEFAULT_SONGS: tp.Dict[str, Path] = {}   # private audio is never named in the repository
SR = 44100
SEG = 176400


def songs() -> tp.Dict[str, Path]:
    spec = os.environ.get("MEMLAB_SONGS")
    if not spec:
        raise SystemExit("set MEMLAB_SONGS=name=/path/a.wav,... (the first song is the reference)")
    return {k: Path(v) for k, v in (item.split("=", 1) for item in spec.split(","))}


def load_song(path: Path) -> torch.Tensor:
    """-> [2, N] float32 at 44.1 kHz, prepared like upstream Separator.separate."""
    import soundfile as sf
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(np.ascontiguousarray(data.T)).float()
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    if sr != SR:
        import torchaudio
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav


def window_starts(n: int, overlap: float = 0.5) -> tp.List[int]:
    """Upstream `Separator._window_starts` arithmetic (copied verbatim for a model-free call)."""
    hop = max(1, int(round(SEG * (1 - overlap))))
    starts = list(range(0, max(n - SEG, 0) + 1, hop))
    if starts[-1] + SEG < n:
        starts.append(n - SEG)
    return starts


def pick(starts: tp.List[int], k: int) -> tp.List[int]:
    """k evenly spaced starts, always including first and last (0 = all)."""
    if k <= 0 or k >= len(starts):
        return starts
    idx = sorted({round(i * (len(starts) - 1) / (k - 1)) for i in range(k)})
    return [starts[i] for i in idx]


def windows(k: int) -> tp.Iterator[tp.Tuple[str, int, torch.Tensor]]:
    """(input name, start, [2, SEG] window) over songs and synthetic cases."""
    ref_song = None
    for name, path in songs().items():
        wav = load_song(path)
        if ref_song is None:
            ref_song = wav
        wav = torch.nn.functional.pad(wav, (0, max(0, SEG - wav.shape[-1])))
        for s in pick(window_starts(wav.shape[-1]), k):
            yield name, s, wav[:, s:s + SEG]
    yield "silence", 0, torch.zeros(2, SEG)
    if ref_song is not None:
        # A padded final window: the last 2.5 s of the first song, zero-padded like a short input.
        tail = ref_song[:, -int(2.5 * SR):]
        yield "tail_pad", 0, torch.nn.functional.pad(tail, (0, SEG - tail.shape[-1]))
