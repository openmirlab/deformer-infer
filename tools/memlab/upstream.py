"""Upstream DeFormer access for the memory lab.

Imports the read-only upstream clone (never edited, never vendored) and loads
release checkpoints, so every measurement runs the original code. The clone
path comes from DEFORMER_UPSTREAM; checkpoints from DEFORMER_INFER_CACHE_DIR.
Reads: deformer (upstream clone), torch.
"""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from pathlib import Path

if "DEFORMER_UPSTREAM" not in os.environ:
    raise SystemExit("set DEFORMER_UPSTREAM to a facebookresearch/DeFormer checkout")
UPSTREAM = Path(os.environ["DEFORMER_UPSTREAM"])
CKPT_DIR = Path(os.environ.get("DEFORMER_INFER_CACHE_DIR", Path.home() / ".cache" / "deformer-infer"))
CHECKPOINTS = {"s": CKPT_DIR / "deformer_s.pt", "m": CKPT_DIR / "deformer_m.pt"}

if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

import deformer  # noqa: E402  (upstream package)
from deformer import Separator, load_model  # noqa: E402,F401


def upstream_commit() -> str:
    """Commit of the upstream clone the lab imports."""
    return subprocess.run(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def load(name: str, device: str = "cuda"):
    """Load release checkpoint `name` ('s' or 'm') with upstream `load_model`."""
    return load_model(CHECKPOINTS[name], device=device)


def set_precision(model, precision: str) -> None:
    """'bf16' keeps upstream autocast; 'fp32' disables it and TF32 (instance override + process flags)."""
    import torch
    if precision == "bf16":
        model.__dict__.pop("_body_autocast", None)
    elif precision == "fp32":
        model._body_autocast = lambda x: contextlib.nullcontext()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False   # PyTorch enables TF32 convolutions by default
    else:
        raise ValueError(precision)
