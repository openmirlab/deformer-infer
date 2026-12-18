"""Out-of-memory guidance: measured requirements and an actionable error, never a silent downgrade.

When a CUDA allocation fails, the session raises DeFormerOutOfMemoryError with
what the configuration needed on the reference GPU, what was free, and the
options in order of accuracy cost. The accuracy-affecting `lowest` profile and
CPU are suggested, never switched to automatically.
Reads: torch.
"""
from __future__ import annotations

import typing as tp

import torch

REFERENCE_GPU = "RTX 4090, torch 2.9.1+cu128"
# Measured per-process GPU memory (NVML, includes the CUDA context) for one window, in GB.
MEASURED_GB: tp.Dict[tp.Tuple[str, str, str], float] = {
    ("m", "exact", "bf16"): 6.7, ("m", "lowest", "bf16"): 5.8, ("m", "exact", "fp32"): 11.1,
    ("m", "reference", "bf16"): 20.9,
    ("s", "exact", "bf16"): 5.9, ("s", "lowest", "bf16"): 4.4, ("s", "exact", "fp32"): 10.3,
    ("s", "reference", "bf16"): 13.9,
}


class DeFormerOutOfMemoryError(RuntimeError):
    """The GPU ran out of memory; the message lists what was needed and what to try."""


def free_gb(device: torch.device) -> tp.Optional[tp.Tuple[float, float]]:
    if device.type != "cuda":
        return None
    free, total = torch.cuda.mem_get_info(device)
    return free / 1e9, total / 1e9


def suggestions(model: str, profile: str, precision: str) -> tp.List[str]:
    """Options in order: same outputs first, then accuracy-affecting ones."""
    out = ["close other processes using this GPU"]
    if profile == "reference":
        out.append("profile='exact' (same outputs, about a third of the memory)")
    if precision == "fp32":
        out.append("precision='bf16' (the upstream default; outputs differ from fp32 by ~0.75%)")
    if model == "m":
        out.append("model='s' (the smaller DeFormer-S; a different model)")
    if profile != "lowest":
        out.append("profile='lowest' (about 0.8-1.5 GB less; outputs differ by a median 0.11%)")
    out.append("device='cpu' (same model, much slower)")
    return out


def oom_error(model: str, profile: str, precision: str, device: torch.device, stage: str) -> DeFormerOutOfMemoryError:
    need = MEASURED_GB.get((model, profile, precision))
    have = free_gb(device)
    lines = [f"GPU out of memory during {stage} ({device}, model={model!r}, profile={profile!r}, "
             f"precision={precision!r})."]
    if need is not None:
        lines.append(f"This configuration used about {need:.1f} GB per process on the reference GPU "
                     f"({REFERENCE_GPU}); other GPUs and drivers differ.")
    if have is not None:
        lines.append(f"Free on the device after releasing this window: {have[0]:.1f} GB of {have[1]:.1f} GB.")
    lines.append("Try, in order: " + "; ".join(suggestions(model, profile, precision)) + ".")
    return DeFormerOutOfMemoryError("\n".join(lines))
