"""Streaming overlap-add: write separated stems block by block with bounded host RAM.

Upstream `Separator.separate` keeps a [12, 2, N] accumulator for the whole song and
returns full-length stems, so host RAM grows ~0.25 GB per minute. Windows are added in
increasing start order, so once the window at s_i is in, every sample before s_{i+1}
is final; this module divides and hands those samples on immediately and keeps only one
window of accumulator. Each sample sees the same additions in the same order and the
same division as upstream, and the optional resampling back to the input rate is the
same strided convolution computed block by block, so the output is bit-identical.
Reads: torch, torchaudio.functional (resample and its sinc kernel); takes an upstream Separator instance.
"""
from __future__ import annotations

import math
import typing as tp
import warnings

import torch

# torchaudio.functional.resample's defaults; upstream calls it without arguments.
_LOWPASS_FILTER_WIDTH = 6
_ROLLOFF = 0.99
_METHOD = "sinc_interp_hann"


class ChunkedResampler:
    """`torchaudio.functional.resample(signal, orig, new)` computed as the signal arrives.

    resample pads the signal by `width` on the left and `width + o` on the right and runs
    one conv1d with stride `o`; output frame f reads padded[f*o : f*o + K]. Frames are
    emitted as soon as their input is complete, with the same kernel and the same input
    per frame. resample's final length is ceil(new * N / o); callers trim to the length
    they need (stream_separate trims to the input length, which is never longer)."""

    def __init__(self, orig_freq: int, new_freq: int, channels: int):
        from torchaudio.functional.functional import _get_sinc_resample_kernel
        gcd = math.gcd(int(orig_freq), int(new_freq))
        self.kernel, self.width = _get_sinc_resample_kernel(
            int(orig_freq), int(new_freq), gcd, _LOWPASS_FILTER_WIDTH, _ROLLOFF, _METHOD, None,
            torch.device("cpu"), torch.float32)
        self.o = int(orig_freq) // gcd
        self.k = self.kernel.shape[-1]
        self.channels = channels
        self.buf = torch.zeros(channels, self.width)   # padded signal from frame `next_frame` on
        self.next_frame = 0
        self.n_input = 0

    def _frames(self, upto: int) -> torch.Tensor:
        count = upto - self.next_frame
        if count <= 0:
            return torch.zeros(self.channels, 0)
        seg = self.buf[:, : (count - 1) * self.o + self.k]
        out = torch.nn.functional.conv1d(seg[:, None], self.kernel, stride=self.o)
        self.buf = self.buf[:, count * self.o:]
        self.next_frame = upto
        return out.transpose(1, 2).reshape(self.channels, -1)

    def push(self, block: torch.Tensor) -> torch.Tensor:
        self.buf = torch.cat([self.buf, block], dim=-1)
        self.n_input += block.shape[-1]
        ready = self.next_frame + max(0, (self.buf.shape[-1] - self.k) // self.o + 1)
        return self._frames(ready)

    def finish(self) -> torch.Tensor:
        self.buf = torch.nn.functional.pad(self.buf, (0, self.width + self.o))
        total = (self.n_input + 2 * self.width + self.o - self.k) // self.o + 1
        return self._frames(total)


def stream_separate(separator, wav: torch.Tensor, sample_rate: tp.Optional[int],
                    stems: tp.Sequence[str], emit: tp.Callable[[tp.Dict[str, torch.Tensor]], None]) -> int:
    """Like upstream `Separator.separate(wav, sample_rate, stems)`, but calls `emit` with
    consecutive {stem: [C, b]} blocks at the input rate instead of returning full stems.
    Returns the number of samples emitted per stem (the input length)."""
    cfg = separator.cfg
    sample_rate = int(sample_rate or cfg.sample_rate)
    wav = wav.float().reshape(-1, wav.shape[-1])
    if wav.shape[0] == 1 and cfg.audio_channels == 2:
        warnings.warn("mono input duplicated to stereo; the model was trained on stereo")
        wav = wav.repeat(2, 1)
    n_in = wav.shape[-1]
    resample = sample_rate != cfg.sample_rate
    if resample:
        import torchaudio
        wav = torchaudio.functional.resample(wav, sample_rate, cfg.sample_rate)
    names = list(stems)
    slots = [cfg.sources.index(name) for name in names]

    seg = cfg.segment_samples
    n = wav.shape[-1]
    wav = torch.nn.functional.pad(wav.float().cpu(), (0, max(0, seg - n)))
    starts = separator._window_starts(wav.shape[-1])
    weight = torch.hann_window(seg, periodic=True).clamp_min(1e-2)
    channels = wav.shape[0]
    # acc/norm hold samples [base, base + seg); upstream's equal-sized slices of its full buffers.
    acc = torch.zeros(len(slots), channels, seg)
    norm = torch.zeros(seg)
    base = 0
    resamplers = ({name: ChunkedResampler(cfg.sample_rate, sample_rate, channels) for name in names}
                  if resample else None)
    emitted = {"model_rate": 0, "out": 0}

    def hand_on(block: torch.Tensor) -> None:      # block: [K', C, b] at the model rate, final values
        keep = max(0, min(block.shape[-1], n - emitted["model_rate"]))   # drop the short-input padding
        emitted["model_rate"] += block.shape[-1]
        block = block[..., :keep]
        if resamplers is None:
            out = {name: block[i] for i, name in enumerate(names)}
        else:
            out = {name: resamplers[name].push(block[i]) for i, name in enumerate(names)}
        _deliver(out)

    def _deliver(out: tp.Dict[str, torch.Tensor]) -> None:
        width = next(iter(out.values())).shape[-1]
        keep = max(0, min(width, n_in - emitted["out"]))
        emitted["out"] += keep
        if keep:
            emit({name: sig[..., :keep].contiguous() for name, sig in out.items()})

    with torch.no_grad():
        for i, s in enumerate(starts):
            chunk = wav[:, s:s + seg].unsqueeze(0).to(separator.device)
            out = separator.model(chunk).float().cpu()[0]                 # [K, C, seg]
            acc += out[slots] * weight
            norm += weight
            end = starts[i + 1] if i + 1 < len(starts) else wav.shape[-1]
            d = end - base
            hand_on(acc[..., :d] / norm[:d].clamp_min(1e-8))
            acc = torch.cat([acc[..., d:], acc.new_zeros(len(slots), channels, d)], dim=-1)
            norm = torch.cat([norm[d:], norm.new_zeros(d)])
            base = end
    if resamplers is not None:
        _deliver({name: r.finish() for name, r in resamplers.items()})
    return emitted["out"]
