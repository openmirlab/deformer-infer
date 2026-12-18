"""Environment record and memory probes for every measurement.

Float results are only valid on the recording stack (article 2), so each run
stores GPU, driver, torch/CUDA/cuDNN, SDPA backend flags and threads. Memory
probes cover the torch allocator (allocated/reserved peaks), NVML per-process
device memory and host peak RSS.
Reads: torch, psutil, pynvml (nvidia-ml-py), resource.
"""
from __future__ import annotations

import os
import platform
import resource
import time
import typing as tp

import torch


def record() -> tp.Dict[str, tp.Any]:
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "threads": torch.get_num_threads(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "sdpa": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        },
        "cpu": platform.processor() or platform.machine(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env.update(gpu=p.name, capability=f"{p.major}.{p.minor}", gpu_total_gb=p.total_memory / 1e9,
                   driver=_nvml(lambda h, n: n.nvmlSystemGetDriverVersion()))
    return env


def _nvml(fn):
    try:
        import pynvml as n
        n.nvmlInit()
        h = n.nvmlDeviceGetHandleByIndex(0)
        return fn(h, n)
    except Exception as e:  # pragma: no cover - diagnostic only
        return f"unavailable: {e}"


def nvml_process_gb() -> tp.Optional[float]:
    """Device memory NVML attributes to this process (includes CUDA context)."""
    def f(h, n):
        for p in n.nvmlDeviceGetComputeRunningProcesses(h):
            if p.pid == os.getpid() and p.usedGpuMemory is not None:
                return p.usedGpuMemory / 1e9
        return None
    out = _nvml(f)
    return out if isinstance(out, float) or out is None else None


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9  # Linux reports KiB; GB = 1e9 B like the prior run_ab numbers


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_peaks():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def gpu_peaks_gb() -> tp.Dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    return {"peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}


def gpu_processes() -> list:
    """Other compute processes on GPU 0 (name, GB): a benchmark is only valid on an idle GPU."""
    def f(h, n):
        out = []
        for p in n.nvmlDeviceGetComputeRunningProcesses(h):
            if p.pid != os.getpid():
                try:
                    name = open(f"/proc/{p.pid}/comm").read().strip()
                except OSError:
                    name = str(p.pid)
                out.append((name, round((p.usedGpuMemory or 0) / 1e9, 2)))
        return out
    out = _nvml(f)
    return out if isinstance(out, list) else []
