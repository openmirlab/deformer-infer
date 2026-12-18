"""Memory profiles and precision for one DeFormer window: the package's execution owner.

Re-runs upstream `DeFormer.forward` step by step, reusing the upstream modules and
methods, and changes only how independent rows are batched and when buffers are
freed. Profiles:

* ``exact`` (default) - lean De-Mix (attention in 24 row groups built from slices,
  MLP in 12 slot groups written into the input's layout, block inputs freed early)
  and a decoder that fuses one slot at a time against the shared skip while the
  up-samplers stay batched (channels_last kept). Bit-identical to upstream on the
  recorded stack (RTX 4090, torch 2.9.1+cu128, bf16) on 226 windows for S and M.
* ``lowest`` - as ``exact`` but the whole decoder runs one slot at a time;
  ~0.8 GB lower peak on M, outputs differ (median 0.11% relative RMS). Opt-in.
* ``reference`` - upstream bottleneck and decoder unchanged (needs ~21 GB for M).

Chunk counts are fixed: other counts were measured to change outputs.
Selective decoding (`slots=`): the De-Mix bottleneck always runs all 12 slots (they
attend to each other); `exact` and `lowest` then fuse only the requested slots,
leaving zero rows for the rest, while `exact` keeps the up-samplers at the full
batch so the requested stems stay bit-identical.
Reads: torch, upstream.model (DeFormer, PerSlotReadout).
"""
from __future__ import annotations

import contextlib
import typing as tp

import torch
import torch.nn.functional as F

from .upstream.model.blocks import PerSlotReadout

PROFILES = ("exact", "lowest", "reference")
PRECISIONS = ("bf16", "fp32")
ACCURACY = {"exact": "bit-identical to upstream on the recorded stack",
            "lowest": "accuracy-affecting (median 0.11% relative RMS vs upstream)",
            "reference": "upstream code path"}
ATTN_GROUPS = 24   # verified: 24 groups (and 6) keep outputs identical; 12 do not
MLP_GROUPS = 12
_AUTOCAST_WEIGHTS = (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.ConvTranspose2d)


def check_options(profile: str, precision: str) -> None:
    if profile not in PROFILES:
        raise ValueError(f"profile={profile!r}; choose one of {PROFILES}")
    if precision not in PRECISIONS:
        raise ValueError(f"precision={precision!r}; choose one of {PRECISIONS}")


def effective_precision(device: torch.device, precision: str) -> str:
    """Upstream only autocasts on CUDA, so a CPU run is fp32 whatever was asked."""
    return precision if device.type == "cuda" else "fp32"


def prepare(model, device: torch.device, precision: str, profile: str):
    """Move a freshly loaded (fp32, CPU) upstream model to its execution form, in place.

    Parameters are frozen (autocast then keeps no weight-cast cache). For bf16 on
    CUDA the weights that autocast casts anyway (Linear/Conv) are stored in bf16:
    identical values, half the memory. Norm and affine parameters stay fp32."""
    check_options(profile, precision)
    model.eval().requires_grad_(False)
    if profile != "reference" and effective_precision(device, precision) == "bf16":
        for mod in model.modules():
            if isinstance(mod, _AUTOCAST_WEIGHTS):
                mod.to(torch.bfloat16)
    return model.to(device)


@contextlib.contextmanager
def _precision(model, spec: torch.Tensor, precision: str):
    if precision == "bf16":
        with model._body_autocast(spec):      # upstream: bf16 autocast on CUDA, no-op on CPU
            yield
        return
    m, c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = m, c


def forward(model, mix: torch.Tensor, *, profile: str = "exact", precision: str = "bf16",
            slots: tp.Optional[tp.Collection[int]] = None) -> torch.Tensor:
    """mix [1, C, L] (L = segment_samples) -> stems [1, K, C, L]; mirrors upstream DeFormer.forward.

    `slots` limits decoding to those slot indices (others come back as zeros); None decodes all."""
    check_options(profile, precision)
    keep = None if slots is None else frozenset(int(k) for k in slots)
    if keep is not None and (not keep or not keep <= set(range(model.n_slots))):
        raise ValueError(f"slots must be a non-empty subset of 0..{model.n_slots - 1}, got {sorted(keep)}")
    B, _, L = mix.shape
    assert L == model.cfg.segment_samples, f"expected {model.cfg.segment_samples} samples, got {L}"
    if profile != "reference" and B != 1:
        raise ValueError("memory profiles run one window per forward (batch_size=1)")
    spec = model._stft(F.pad(mix, (0, model.cfg.stft_padding())))
    with _precision(model, spec, precision):
        latent, levels = model._encode(spec)
        del spec
        bottleneck = model.bottleneck if profile == "reference" else _lean_bottleneck(model.bottleneck)
        latents = bottleneck(latent)
        del latent
        decode = {"reference": model._decode, "exact": _decode_shared_skip(model, keep),
                  "lowest": _decode_per_slot(model, keep)}[profile]
        stems_spec = decode(latents.permute(0, 1, 4, 2, 3).flatten(0, 1), levels, model.n_slots)
        if keep is not None:          # skipped rows only carry up-sampler biases; return clean zeros
            stems_spec[[k for k in range(model.n_slots) if k not in keep]] = 0
    return model._istft(stems_spec, B)[..., :L]


# ---------------------------------------------------------------- De-Mix bottleneck

def _bounds(n: int, groups: int) -> tp.List[tp.Tuple[int, int]]:
    """[start, end) ranges exactly as torch.chunk(groups) cuts n rows."""
    out, i = [], 0
    for c in torch.empty(n, device="meta").chunk(groups):
        out.append((i, i + len(c)))
        i += len(c)
    return out


def _lean_block(block, box: list) -> torch.Tensor:
    """Upstream AxialJointBlock.forward with identical per-chunk op inputs; consumes box[0]."""
    x = box.pop()
    B, K, Fr, T, C = x.shape
    out = None
    for a, b in _bounds(Fr, ATTN_GROUPS):            # time attention: rows are frequency bins
        y = block.time_attn(x[:, :, a:b].permute(0, 2, 1, 3, 4).reshape(b - a, K * T, C))
        out = y.new_empty((Fr, K * T, C)) if out is None else out
        out[a:b] = y
        del y
    del x
    x = out.view(B, Fr, K, T, C).permute(0, 2, 1, 3, 4)
    out = None
    for a, b in _bounds(T, ATTN_GROUPS):             # frequency attention: rows are frames
        y = block.freq_attn(x[:, :, :, a:b].permute(0, 3, 1, 2, 4).reshape(b - a, K * Fr, C))
        out = y.new_empty((T, K * Fr, C)) if out is None else out
        out[a:b] = y
        del y
    del x
    x = out.view(B, T, K, Fr, C).permute(0, 2, 3, 1, 4)
    del out
    res, i = torch.empty_like(x), 0                  # upstream returns the MLP output in x's layout
    for piece in x.chunk(MLP_GROUPS, dim=1):
        res.narrow(1, i, piece.shape[1]).copy_(block.mlp(piece))
        i += piece.shape[1]
    return res


def _lean_bottleneck(bn):
    def run(x: torch.Tensor) -> torch.Tensor:
        # Upstream DeMixBottleneck.forward (eval path); each block consumes its input.
        B, C, Fr, T = x.shape
        assert B == 1
        h = bn.expand(x.permute(0, 2, 3, 1)).view(B, Fr, T, bn.n_slots, bn.width)
        h = h.permute(0, 3, 1, 2, 4) + bn.embed
        for block in bn.blocks:
            box = [h]
            del h
            h = _lean_block(block, box)
        return bn.contract(h) * bn.affine_scale + bn.affine_shift
    return run


# ---------------------------------------------------------------- decoder

def _decode_shared_skip(model, keep: tp.Optional[frozenset] = None):
    """Upstream `_decode` without skip.repeat_interleave: slot k's fusion reads the shared skip
    (same values and layout as the repeated slice); up-samplers run on all K rows as upstream.
    With `keep`, only those slots are fused; the other rows stay zero (the up-samplers treat
    rows independently, so the kept rows are unchanged)."""
    def decode(x, levels, rows_per_item):
        for fusion, upsample, (skip, sizes, sizes_in) in zip(model.fusions, model.upsamplers, reversed(levels)):
            out = None
            for k in range(rows_per_item):
                if keep is not None and k not in keep:
                    continue
                y = fusion._fuse(x[k:k + 1], skip)
                if out is None:   # torch.cat would keep this (channels_last) format; so must we
                    fmt = (torch.channels_last if y.is_contiguous(memory_format=torch.channels_last)
                           else torch.contiguous_format)
                    out = torch.empty((rows_per_item,) + y.shape[1:], dtype=y.dtype, device=y.device,
                                      memory_format=fmt)
                    if keep is not None:
                        out.zero_()
                out[k:k + 1] = y
                del y
            del x
            x = upsample(out, sizes, sizes_in)
            del out
        return x
    return decode


def _decode_per_slot(model, keep: tp.Optional[frozenset] = None):
    """Whole decoder one slot at a time (up-samplers at batch 1): lowest memory, outputs differ."""
    def decode(x, levels, rows_per_item):
        xs = x.unflatten(0, (-1, rows_per_item))
        outs = []
        for k in range(rows_per_item):
            if keep is not None and k not in keep:
                outs.append(None)
                continue
            h = xs[:, k]
            for fusion, upsample, (skip, sizes, sizes_in) in zip(model.fusions, model.upsamplers, reversed(levels)):
                h = fusion._fuse(h, skip)
                up = upsample.slots[k] if isinstance(upsample, PerSlotReadout) else upsample
                h = up(h, sizes, sizes_in)
            outs.append(h)
        like = next(o for o in outs if o is not None)
        outs = [torch.zeros_like(like) if o is None else o for o in outs]
        return torch.stack(outs, dim=1).flatten(0, 1)
    return decode
