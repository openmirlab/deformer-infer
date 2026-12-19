"""DeFormerSession: the package's model lifecycle and the result it returns.

load() resolves the device, verifies or downloads the pinned checkpoint, builds
the upstream model and prepares it for the chosen precision/profile; infer()
requires a ready session and reuses the loaded model on every call; release()
frees the model and device memory but keeps the checkpoint on disk; close() is
terminal and idempotent. Whole-song overlap-add is upstream `Separator`, driving
a one-window runner from `execution`.
separate_to_files() runs the same windows through `streaming` and writes stems block
by block, so host RAM stays flat for long inputs; its files equal infer() + save().
An out-of-memory error leaves a ready session ready (the window's buffers are
freed) and is re-raised as DeFormerOutOfMemoryError with concrete options.
Reads: download, device, execution, memory, audio, streaming, upstream (load_model, Separator, SLOT_NAMES).
"""
from __future__ import annotations

import dataclasses
import gc
import threading
import time
import typing as tp
from pathlib import Path

import torch

from . import audio as _audio
from . import download as _download
from . import execution
from . import streaming as _streaming
from .device import resolve_device
from .memory import oom_error
from .upstream.model import SLOT_NAMES


@dataclasses.dataclass(frozen=True)
class DeFormerResult:
    """Separated stems, each [2, N] float32 at the input's sample rate and length.

    `stems` keeps the upstream slot order for the requested names; only those stems
    are decoded (the shared bottleneck always runs for all 12). `execution`
    records the effective model, precision, profile, overlap, device and timing."""
    stems: tp.Dict[str, torch.Tensor]
    sample_rate: int
    execution: tp.Dict[str, tp.Any]

    def save(self, directory: tp.Union[str, Path], fmt: str = "wav_float32", gain_db: float = 0.0,
             name_template: str = "{stem}") -> tp.Dict[str, Path]:
        """Write every stem to `directory`; returns {stem: written path}."""
        _audio.check_format(fmt)
        d = Path(directory)
        return {k: _audio.write_stem(d / name_template.format(stem=k), v, self.sample_rate, fmt, gain_db)
                for k, v in self.stems.items()}


@dataclasses.dataclass(frozen=True)
class DeFormerFileResult:
    """Stems written by `separate_to_files`: {stem: path}, plus the same `execution` record."""
    paths: tp.Dict[str, Path]
    sample_rate: int
    execution: tp.Dict[str, tp.Any]


class _WindowRunner(torch.nn.Module):
    """Gives upstream Separator a model whose forward is the selected execution profile."""

    def __init__(self, model, profile: str, precision: str):
        super().__init__()
        self.model, self.cfg, self.profile, self.precision = model, model.cfg, profile, precision
        self.slots: tp.Optional[tp.List[int]] = None   # set per infer() call, under the session lock

    def forward(self, mix: torch.Tensor) -> torch.Tensor:
        return execution.forward(self.model, mix, profile=self.profile, precision=self.precision,
                                 slots=self.slots)


def check_stems(stems: tp.Optional[tp.Sequence[str]]) -> tp.Optional[tp.List[str]]:
    if stems is None:
        return None
    if isinstance(stems, str):
        stems = [stems]
    unknown = [s for s in stems if s not in SLOT_NAMES]
    if unknown or not stems:
        raise ValueError(f"unknown stems {unknown or stems}; choose from {list(SLOT_NAMES)}")
    return [s for s in SLOT_NAMES if s in set(stems)]


class DeFormerSession:
    """Reusable separator: load once, infer many times.

        with DeFormerSession("m") as s:
            result = s.infer("song.wav")
            result.save("separated/song")
    """

    def __init__(self, model: str = "m", *, device: tp.Union[str, torch.device, None] = "auto",
                 precision: str = "bf16", profile: str = "exact", overlap: float = 0.5,
                 cache_dir: tp.Optional[tp.Union[str, Path]] = None,
                 checkpoint_path: tp.Optional[tp.Union[str, Path]] = None,
                 checkpoint_sha256: tp.Optional[str] = None,
                 token: tp.Optional[tp.Union[str, bool]] = None, download: bool = True):
        execution.check_options(profile, precision)
        if not 0.0 <= overlap < 1.0:
            raise ValueError(f"overlap must be in [0, 1), got {overlap}")
        if checkpoint_path is None:
            _download.get_checkpoint(model)        # unknown model names fail here, before any work
        self.model_name, self.precision, self.profile, self.overlap = model, precision, profile, overlap
        self._device_request = device
        self._ckpt = dict(checkpoint_path=checkpoint_path, checkpoint_sha256=checkpoint_sha256, cache_dir=cache_dir)
        self._token, self._download = token, download
        self._model = self._separator = self._device = None
        self._status = "new"
        self._error: tp.Optional[BaseException] = None
        self._lock = threading.RLock()
        self.load_seconds: tp.Optional[float] = None

    # ------------------------------------------------------------------ lifecycle
    @property
    def status(self) -> str:
        """'new', 'loading', 'ready', 'failed', 'released' or 'closed'."""
        return self._status

    @property
    def device(self) -> tp.Optional[torch.device]:
        return self._device

    def load(self) -> "DeFormerSession":
        with self._lock:
            if self._status == "closed":
                raise RuntimeError("session is closed")
            if self._status == "ready":
                return self
            self._status = "loading"
            try:
                t0 = time.perf_counter()
                dev = resolve_device(self._device_request)
                path = _download.ensure(self.model_name, token=self._token, download=self._download, **self._ckpt)
                from .upstream.inference import Separator, load_model
                model = execution.prepare(load_model(path, device="cpu"), dev, self.precision, self.profile)
                self._separator = Separator(_WindowRunner(model, self.profile, self.precision),
                                            overlap=self.overlap, batch_size=1)
                self._model, self._device = model, dev
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                self.load_seconds = time.perf_counter() - t0
                self._status, self._error = "ready", None
            except torch.OutOfMemoryError as e:
                self._model = self._separator = None
                gc.collect()
                torch.cuda.empty_cache()
                err = oom_error(self.model_name, self.profile, self.precision, dev, "load")
                self._status, self._error = "failed", err
                raise err from e
            except BaseException as e:
                self._model = self._separator = None
                self._status, self._error = "failed", e
                raise
            return self

    def infer(self, audio: _audio.AudioInput, sample_rate: tp.Optional[int] = None,
              stems: tp.Optional[tp.Sequence[str]] = None) -> DeFormerResult:
        """Separate one input (path, or array/tensor with `sample_rate`). Requires load()."""
        names = check_stems(stems)
        wav, sr = _audio.load_input(audio, sample_rate)
        out, info = self._run(wav, sr, names, lambda: self._separator.separate(wav, sr, stems=names))
        info["decoded_stems"] = list(out)
        return DeFormerResult(stems=out, sample_rate=sr, execution=info)

    def separate_to_files(self, audio: _audio.AudioInput, out_dir: tp.Union[str, Path],
                          sample_rate: tp.Optional[int] = None, stems: tp.Optional[tp.Sequence[str]] = None,
                          fmt: str = "wav_float32", gain_db: float = 0.0,
                          name_template: str = "{stem}") -> DeFormerFileResult:
        """Separate one input straight to per-stem files with bounded host RAM. Requires load().

        The files equal `infer(...).save(out_dir, fmt, gain_db, name_template)`; only one
        window of results is held in memory. For FLAC, a block that would clip stops the
        run, removes the partial files and raises (see `audio.StemFileWriter`)."""
        selected = check_stems(stems)
        _audio.check_format(fmt)
        wav, sr = _audio.load_input(audio, sample_rate)
        names = selected or list(SLOT_NAMES)
        d = Path(out_dir)
        paths = {k: d / name_template.format(stem=k) for k in names}

        def run():
            cfg = self._separator.cfg
            channels = cfg.audio_channels if wav.shape[0] == 1 else wav.shape[0]
            with _audio.StemFileWriter(paths, sr, channels, fmt, gain_db) as writer:
                _streaming.stream_separate(self._separator, wav, sr, names, writer.write)
                return writer.close()

        written, info = self._run(wav, sr, selected, run)
        info["decoded_stems"] = list(written)
        return DeFormerFileResult(paths=written, sample_rate=sr, execution=info)

    def _run(self, wav: torch.Tensor, sr: int, names: tp.Optional[tp.List[str]], work):
        """Shared by infer() and separate_to_files(): ready check, stem selection, OOM handling."""
        with self._lock:
            if self._status != "ready":
                raise RuntimeError(f"session is {self._status!r}; call load() before infer()")
            t0 = time.perf_counter()
            runner = self._separator.model
            runner.slots = None if names is None else [SLOT_NAMES.index(n) for n in names]
            try:
                with torch.inference_mode():
                    out = work()
            except torch.OutOfMemoryError as e:
                e.__traceback__ = None   # the traceback's frames hold the window's GPU tensors
                oom = e
            else:
                oom = None
            finally:
                runner.slots = None
            if oom is not None:      # raise outside the except block so the window's tensors can be freed
                gc.collect()
                torch.cuda.empty_cache()
                raise oom_error(self.model_name, self.profile, self.precision, self._device, "inference") from oom
            if self._device.type == "cuda":
                torch.cuda.synchronize(self._device)
            elapsed = time.perf_counter() - t0
        info = {"model": self.model_name, "profile": self.profile,
                "precision": execution.effective_precision(self._device, self.precision),
                "requested_precision": self.precision, "accuracy": execution.ACCURACY[self.profile],
                "decoded_stems": None, "overlap": self.overlap,
                "device": str(self._device), "input_channels": int(wav.shape[0]),
                "input_samples": int(wav.shape[1]), "seconds": elapsed,
                "real_time_factor": elapsed / (wav.shape[1] / sr)}
        return out, info

    def release(self) -> None:
        """Free the model and device memory; the checkpoint stays on disk; load() may be called again."""
        with self._lock:
            had_cuda = self._device is not None and self._device.type == "cuda"
            self._model = self._separator = None
            gc.collect()
            if had_cuda:
                torch.cuda.empty_cache()
            if self._status not in ("closed", "new", "failed"):
                self._status = "released"

    def close(self) -> None:
        with self._lock:
            if self._status == "closed":
                return
            self.release()
            self._status = "closed"

    def cache_info(self) -> dict:
        info = _download.cache_info(self.model_name, **self._ckpt)
        info.update(status=self._status, loaded=self._model is not None)
        return info

    def __enter__(self) -> "DeFormerSession":
        return self.load()

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return (f"DeFormerSession(model={self.model_name!r}, precision={self.precision!r}, "
                f"profile={self.profile!r}, status={self._status!r})")
