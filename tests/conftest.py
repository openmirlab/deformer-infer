"""Shared fixtures: a tiny random-weight DeFormer checkpoint and a network guard.

Tests not marked `network` or `realweights` may not open non-loopback sockets,
so an accidental download fails loudly instead of silently using the network.
Reads: deformer_infer.upstream (DeFormer, DeFormerConfig, export_checkpoint), torch.
"""
import socket

import pytest
import torch

from deformer_infer.upstream.inference import export_checkpoint
from deformer_infer.upstream.model import DeFormer, DeFormerConfig


class NetworkAccessBlocked(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _block_network(request, monkeypatch):
    if request.node.get_closest_marker("network") or request.node.get_closest_marker("realweights"):
        return
    real = socket.socket.connect

    def guarded(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if isinstance(host, str) and host not in ("127.0.0.1", "::1", "localhost") and not host.startswith("/"):
            raise NetworkAccessBlocked(f"test tried to reach {address}")
        return real(self, address)
    monkeypatch.setattr(socket.socket, "connect", guarded)


TINY = dict(dims=[4, 16, 32], slot_width=32, n_demix_layers=1, mlp_ratio=2.0)


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory):
    """A real-format release checkpoint with a tiny random architecture (CPU-fast)."""
    torch.manual_seed(0)
    model = DeFormer(DeFormerConfig(**TINY))
    with torch.no_grad():   # upstream zero-inits residual branches; make every path non-trivial
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    path = tmp_path_factory.mktemp("ckpt") / "tiny.pt"
    export_checkpoint(model, path)
    return path


@pytest.fixture(scope="session")
def mix_44k():
    """6 s deterministic stereo signal: tones, noise bursts, then 1 s of digital silence."""
    g = torch.Generator().manual_seed(1)
    sr, n = 44100, 6 * 44100
    t = torch.arange(n) / sr
    x = 0.2 * torch.sin(2 * torch.pi * 110 * t) + 0.1 * torch.sin(2 * torch.pi * 440 * t)
    bursts = (torch.rand(n, generator=g) - 0.5) * ((t * 2) % 1 < 0.05)
    x = torch.stack([x + bursts, x - 0.5 * bursts])
    x[:, 5 * sr:] = 0
    return x, sr
