"""Device selection: 'auto', 'cpu', 'cuda', 'cuda:N'; explicit choices are honoured or fail.

'auto' (or None) resolves to cuda if available else cpu. An explicit CUDA request
on a machine without it, or an invalid index, raises instead of silently falling
back. Apple 'mps' is out of scope for OpenMIRLab packages and raises.
Reads: torch.
"""
from __future__ import annotations

import typing as tp

import torch


def resolve_device(device: tp.Optional[tp.Union[str, torch.device]] = "auto") -> torch.device:
    if device is None or (isinstance(device, str) and device == "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type == "mps":
        raise ValueError("device='mps' is not supported by deformer-infer (Apple MPS/MLX are out of scope)")
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"device={str(device)!r} requested but CUDA is not available")
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise RuntimeError(f"device={str(device)!r} requested but only {torch.cuda.device_count()} CUDA device(s)")
        return dev
    if dev.type == "cpu":
        return dev
    raise ValueError(f"unsupported device {str(device)!r}; use 'auto', 'cpu', 'cuda' or 'cuda:N'")
