"""Checkpoint location, download and integrity: one resolver for loader and status.

`resolve()` answers "where would this checkpoint come from" without touching the
network; `ensure()` (the loader) and `cache_info()` (status) both call it, so the
status report can never drift from what loading actually does. Downloads go
through huggingface_hub at the pinned revision; every file is SHA-256 verified
before use, with a small marker so an unchanged file is hashed once.
Reads: checkpoints (registry), huggingface_hub, hashlib.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import typing as tp
from pathlib import Path

from .checkpoints import Checkpoint, get_checkpoint

CACHE_ENV = "DEFORMER_INFER_CACHE_DIR"
DEFAULT_CACHE = Path.home() / ".cache" / "deformer-infer"


class ChecksumMismatchError(RuntimeError):
    """A checkpoint file does not match its expected SHA-256."""


class CheckpointAccessError(RuntimeError):
    """The gated Hugging Face repository refused the download."""


class CheckpointNotFoundError(FileNotFoundError):
    """No local checkpoint and downloading was not allowed."""


def cache_root(cache_dir: tp.Optional[tp.Union[str, Path]] = None) -> Path:
    """Explicit argument, else $DEFORMER_INFER_CACHE_DIR, else ~/.cache/deformer-infer."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser().absolute()
    env = os.environ.get(CACHE_ENV)
    return Path(env).expanduser().absolute() if env else DEFAULT_CACHE


@dataclasses.dataclass(frozen=True)
class Resolution:
    """Where a checkpoint is (or would be) found. `source` is one of
    'explicit', 'manual', 'hf_cache' or 'missing'."""
    model: str
    source: str
    path: tp.Optional[Path]
    expected_sha256: tp.Optional[str]
    checkpoint: tp.Optional[Checkpoint]


def resolve(model: str = "m", *, checkpoint_path: tp.Optional[tp.Union[str, Path]] = None,
            checkpoint_sha256: tp.Optional[str] = None,
            cache_dir: tp.Optional[tp.Union[str, Path]] = None) -> Resolution:
    """Read-only lookup, in order: explicit path, manual file in the cache root, pinned HF cache."""
    if checkpoint_path is not None:
        p = Path(checkpoint_path).expanduser().absolute()
        return Resolution(model, "explicit" if p.is_file() else "missing", p if p.is_file() else None,
                          checkpoint_sha256, None)
    ck = get_checkpoint(model)
    root = cache_root(cache_dir)
    manual = root / ck.filename
    if manual.is_file():
        return Resolution(model, "manual", manual, ck.sha256, ck)
    from huggingface_hub import try_to_load_from_cache
    hit = try_to_load_from_cache(ck.repo_id, ck.filename, cache_dir=str(root / "hf"), revision=ck.revision)
    if isinstance(hit, str) and Path(hit).is_file():
        return Resolution(model, "hf_cache", Path(hit), ck.sha256, ck)
    return Resolution(model, "missing", None, ck.sha256, ck)


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _marker(root: Path, expected: str) -> Path:
    return root / ".verified" / f"{expected}.json"


def verify(path: Path, expected: str, root: Path) -> None:
    """Raise ChecksumMismatchError unless `path` hashes to `expected`; cache a pass by (path, size, mtime)."""
    real = path.resolve()
    st = real.stat()
    stamp = {"path": str(real), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    mark = _marker(root, expected)
    try:
        if json.loads(mark.read_text()) == stamp:
            return
    except (OSError, ValueError):
        pass
    actual = sha256_file(real)
    if actual != expected:
        raise ChecksumMismatchError(f"{path}: sha256 {actual} != expected {expected}; "
                                    "delete the file and download again")
    try:
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.write_text(json.dumps(stamp))
    except OSError:
        pass  # a read-only cache only costs a re-hash next time


def ensure(model: str = "m", *, checkpoint_path: tp.Optional[tp.Union[str, Path]] = None,
           checkpoint_sha256: tp.Optional[str] = None, cache_dir: tp.Optional[tp.Union[str, Path]] = None,
           token: tp.Optional[tp.Union[str, bool]] = None, download: bool = True) -> Path:
    """Return a verified local checkpoint path, downloading at the pinned revision if needed.

    An explicit `checkpoint_path` is verified only when `checkpoint_sha256` is given
    (it may be a file this package does not know)."""
    root = cache_root(cache_dir)
    r = resolve(model, checkpoint_path=checkpoint_path, checkpoint_sha256=checkpoint_sha256, cache_dir=cache_dir)
    if r.source == "explicit":
        if r.expected_sha256:
            verify(r.path, r.expected_sha256, root)
        return r.path
    if checkpoint_path is not None:
        raise CheckpointNotFoundError(f"checkpoint_path {checkpoint_path} does not exist")
    if r.source == "missing":
        if not download:
            raise CheckpointNotFoundError(
                f"{r.checkpoint.filename} is not cached under {root}; allow download or place the file there")
        path = _download(r.checkpoint, root, token)
    else:
        path = r.path
    verify(path, r.expected_sha256, root)
    return path


def _download(ck: Checkpoint, root: Path, token) -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    try:
        return Path(hf_hub_download(ck.repo_id, ck.filename, revision=ck.revision,
                                    cache_dir=str(root / "hf"), token=token))
    except (GatedRepoError, RepositoryNotFoundError) as e:
        raise CheckpointAccessError(
            f"Hugging Face refused {ck.repo_id}/{ck.filename}. The DeFormer weights are gated: accept the "
            f"access form at https://huggingface.co/{ck.repo_id}, then run `hf auth login` "
            "or pass token=/HF_TOKEN. Alternatively download the file manually and place it at "
            f"{root / ck.filename}.") from e


def cache_info(model: str = "m", *, checkpoint_path=None, checkpoint_sha256=None, cache_dir=None) -> dict:
    """Status without side effects: same resolver as `ensure`, never downloads or creates directories."""
    r = resolve(model, checkpoint_path=checkpoint_path, checkpoint_sha256=checkpoint_sha256, cache_dir=cache_dir)
    ck = r.checkpoint
    return {"model": model, "source": r.source, "cached": r.path is not None,
            "path": str(r.path) if r.path else None, "cache_root": str(cache_root(cache_dir)),
            "expected_sha256": r.expected_sha256,
            "repo_id": ck.repo_id if ck else None, "revision": ck.revision if ck else None,
            "filename": ck.filename if ck else None, "size_bytes": ck.size_bytes if ck else None}
