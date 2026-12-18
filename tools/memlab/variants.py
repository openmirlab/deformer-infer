"""Execution-shape profiles applied to an upstream DeFormer instance.

Each profile only changes how independent rows are batched (instance-level
forward overrides); weights, op order inside a row and cross-stem attention are
untouched. Whether the outputs stay identical is measured, never assumed.
Reads: torch, upstream deformer model classes (duck-typed).
"""
from __future__ import annotations

import dataclasses
import typing as tp

import torch

Split = tp.Optional[tp.Tuple[str, int]]   # ("split", rows per chunk) | ("chunks", n chunks) | None


@dataclasses.dataclass(frozen=True)
class Profile:
    name: str
    attn: Split = None          # De-Mix time/freq attention, batch axis (dim 0)
    mlp: Split = None           # De-Mix MLP, slot axis (dim 1)
    fusion: Split = None        # decoder fusion, batch axis (dim 0 = slots when B=1)
    mlp_into_input_layout: bool = False   # write MLP chunks into a tensor laid out like its input
    decoder_per_slot: bool = False        # run the whole shared decoder one slot at a time (skip not repeated)
    frozen: bool = False                  # requires_grad_(False): autocast then keeps no weight-cast cache
    weight_bf16: bool = False             # store autocast-cast weights (Linear/Conv) in bf16 (CUDA only)
    attn_into: bool = False               # write attention chunks into one preallocated output (no chunk list + cat)
    demix_lean: bool = False              # De-Mix: build each attention chunk's input from a slice, drop block inputs early
    decoder_no_repeat: bool = False       # fusion one slot at a time against the shared skip; up-samplers stay batched


PROFILES = {p.name: p for p in [
    Profile("upstream"),
    Profile("A_fusion3", fusion=("split", 3)),
    Profile("B_attn32_fusion1", attn=("split", 32), fusion=("split", 1)),
    Profile("C_attn6_mlp6_fusion1", attn=("chunks", 6), mlp=("chunks", 6), fusion=("split", 1)),
    Profile("attn6_fusion1", attn=("chunks", 6), fusion=("split", 1)),
    Profile("C_layout", attn=("chunks", 6), mlp=("chunks", 6), fusion=("split", 1), mlp_into_input_layout=True),
    Profile("C_frozen", attn=("chunks", 6), mlp=("chunks", 6), fusion=("split", 1), mlp_into_input_layout=True,
            frozen=True),
    Profile("C_wbf16", attn=("chunks", 6), mlp=("chunks", 6), fusion=("split", 1), mlp_into_input_layout=True,
            frozen=True, weight_bf16=True),
    Profile("D_perslot", attn=("chunks", 6), mlp=("chunks", 6), mlp_into_input_layout=True, decoder_per_slot=True),
    Profile("E_into6", attn=("chunks", 6), attn_into=True, mlp=("chunks", 6), mlp_into_input_layout=True,
            decoder_per_slot=True, frozen=True),
    Profile("E_into12", attn=("chunks", 12), attn_into=True, mlp=("chunks", 12), mlp_into_input_layout=True,
            decoder_per_slot=True, frozen=True),
    Profile("E_into24", attn=("chunks", 24), attn_into=True, mlp=("chunks", 12), mlp_into_input_layout=True,
            decoder_per_slot=True, frozen=True),
    Profile("F_lean6", attn=("chunks", 6), mlp=("chunks", 6), demix_lean=True, decoder_per_slot=True, frozen=True),
    Profile("F_lean12", attn=("chunks", 12), mlp=("chunks", 12), demix_lean=True, decoder_per_slot=True, frozen=True),
    Profile("F_lean24", attn=("chunks", 24), mlp=("chunks", 12), demix_lean=True, decoder_per_slot=True, frozen=True),
    Profile("F_lean24_wbf16", attn=("chunks", 24), mlp=("chunks", 12), demix_lean=True, decoder_per_slot=True,
            frozen=True, weight_bf16=True),
    Profile("G_lean6", attn=("chunks", 6), mlp=("chunks", 6), demix_lean=True, decoder_no_repeat=True,
            frozen=True, weight_bf16=True),
    Profile("G_lean24", attn=("chunks", 24), mlp=("chunks", 12), demix_lean=True, decoder_no_repeat=True,
            frozen=True, weight_bf16=True),
    Profile("G_split16", attn=("split", 16), mlp=("chunks", 12), demix_lean=True, decoder_no_repeat=True,
            frozen=True, weight_bf16=True),
    Profile("G_split8", attn=("split", 8), mlp=("chunks", 12), demix_lean=True, decoder_no_repeat=True,
            frozen=True, weight_bf16=True),
    Profile("H_lean24", attn=("chunks", 24), mlp=("chunks", 12), demix_lean=True, decoder_no_repeat=True,
            frozen=True, weight_bf16=True),
    Profile("H_split8", attn=("split", 8), mlp=("chunks", 12), demix_lean=True, decoder_no_repeat=True,
            frozen=True, weight_bf16=True),
    Profile("H_lean24_fp", attn=("chunks", 24), mlp=("chunks", 12), demix_lean=True, decoder_no_repeat=True,
            frozen=True),   # H without bf16 weight storage: for fp32 precision and CPU
    Profile("D_perslot_frozen", attn=("chunks", 6), mlp=("chunks", 6), mlp_into_input_layout=True,
            decoder_per_slot=True, frozen=True),
]}

AUTOCAST_WEIGHT_MODULES = (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.ConvTranspose2d)


def _pieces(t: torch.Tensor, how: Split, dim: int) -> tp.Sequence[torch.Tensor]:
    if how is None:
        return (t,)
    kind, n = how
    return t.split(n, dim=dim) if kind == "split" else t.chunk(n, dim=dim)


def _run(fn, t: torch.Tensor, how: Split, dim: int, into: bool = False) -> torch.Tensor:
    parts = _pieces(t, how, dim)
    if len(parts) == 1:
        return fn(parts[0])
    if not into:
        return torch.cat([fn(p) for p in parts], dim=dim)
    out, i = None, 0
    for p in parts:
        y = fn(p)
        if out is None:   # same shape/dtype/contiguous layout torch.cat would return
            out = y.new_empty(t.shape[:dim] + (t.shape[dim],) + y.shape[dim + 1:])
        out.narrow(dim, i, y.shape[dim]).copy_(y)
        i += y.shape[dim]
        del y
    return out


def _axial_forward(block, prof: Profile):
    def forward(x: torch.Tensor) -> torch.Tensor:
        # Same data flow as upstream AxialJointBlock.forward, with batched rows split.
        B, K, Fr, T, C = x.shape
        h = _run(block.time_attn, x.permute(0, 2, 1, 3, 4).reshape(B * Fr, K * T, C), prof.attn, 0, prof.attn_into)
        x = h.view(B, Fr, K, T, C).permute(0, 2, 1, 3, 4)
        h = _run(block.freq_attn, x.permute(0, 3, 1, 2, 4).reshape(B * T, K * Fr, C), prof.attn, 0, prof.attn_into)
        x = h.view(B, T, K, Fr, C).permute(0, 2, 3, 1, 4)
        if prof.mlp_into_input_layout and prof.mlp is not None:
            out, i = torch.empty_like(x), 0          # same strides as x (dense, permuted)
            for piece in _pieces(x, prof.mlp, 1):
                out.narrow(1, i, piece.shape[1]).copy_(block.mlp(piece))
                i += piece.shape[1]
            return out
        return _run(block.mlp, x, prof.mlp, 1)
    return forward


def _bounds(n: int, how: Split) -> tp.List[tp.Tuple[int, int]]:
    """[start, end) row ranges exactly as torch.split / torch.chunk would cut n rows."""
    sizes = [len(c) for c in _pieces(torch.empty(n, device="meta"), how, 0)]
    out, i = [], 0
    for k in sizes:
        out.append((i, i + k))
        i += k
    return out


def _lean_block(block, box: list, prof: Profile) -> torch.Tensor:
    """AxialJointBlock.forward with identical per-chunk op inputs, built from slices; consumes box[0]."""
    x = box.pop()
    B, K, Fr, T, C = x.shape
    assert B == 1, "lean De-Mix path assumes one window per forward"
    out = None
    for a, b in _bounds(Fr, prof.attn):   # time attention rows are (b, fr)
        y = block.time_attn(x[:, :, a:b].permute(0, 2, 1, 3, 4).reshape(b - a, K * T, C))
        out = y.new_empty((Fr, K * T, C)) if out is None else out
        out[a:b] = y
        del y
    del x
    x = out.view(B, Fr, K, T, C).permute(0, 2, 1, 3, 4)
    out = None
    for a, b in _bounds(T, prof.attn):    # frequency attention rows are (b, t)
        y = block.freq_attn(x[:, :, :, a:b].permute(0, 3, 1, 2, 4).reshape(b - a, K * Fr, C))
        out = y.new_empty((T, K * Fr, C)) if out is None else out
        out[a:b] = y
        del y
    del x
    x = out.view(B, T, K, Fr, C).permute(0, 2, 3, 1, 4)
    del out
    res, i = torch.empty_like(x), 0
    for piece in _pieces(x, prof.mlp, 1):
        res.narrow(1, i, piece.shape[1]).copy_(block.mlp(piece))
        i += piece.shape[1]
    return res


def _lean_bottleneck(bn, prof: Profile):
    def forward(x: torch.Tensor) -> torch.Tensor:
        # Same as upstream DeMixBottleneck.forward (eval path); blocks consume their input.
        B, C, Fr, T = x.shape
        h = bn.expand(x.permute(0, 2, 3, 1)).view(B, Fr, T, bn.n_slots, bn.width)
        h = h.permute(0, 3, 1, 2, 4) + bn.embed
        for block in bn.blocks:
            box = [h]
            del h
            h = _lean_block(block, box, prof)
        return bn.contract(h) * bn.affine_scale + bn.affine_shift
    return forward


def _fusion_forward(layer, how: Split):
    def forward(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        xs, ss = _pieces(x, how, 0), _pieces(skip, how, 0)
        return torch.cat([layer._fuse(a, b) for a, b in zip(xs, ss)], dim=0)
    return forward


def _decode_per_slot(model):
    """Upstream `_decode` with the K slots run one at a time through every decoder stage.

    Slot k sees exactly the rows upstream gives it (fusion rows k, the shared skip, readout k);
    only the batch the up-samplers run at changes (1 instead of K)."""
    from deformer.model.blocks import PerSlotReadout

    def decode(x, levels, rows_per_item, summed_readout=False):
        assert not summed_readout, "training-only additivity probe is not supported"
        xs = x.unflatten(0, (-1, rows_per_item))
        outs = []
        for k in range(rows_per_item):
            h = xs[:, k]
            for fusion, upsample, (skip, sizes, sizes_in) in zip(model.fusions, model.upsamplers, reversed(levels)):
                h = fusion(h, skip)
                up = upsample.slots[k] if isinstance(upsample, PerSlotReadout) else upsample
                h = up(h, sizes, sizes_in)
            outs.append(h)
        return torch.stack(outs, dim=1).flatten(0, 1)
    return decode


def _decode_no_repeat(model):
    """Upstream `_decode` without materialising skip.repeat_interleave: each fusion row block k reads the
    shared skip directly (same values and contiguous layout as the repeated slice); up-samplers run on
    the full K-row batch exactly as upstream."""
    def decode(x, levels, rows_per_item, summed_readout=False):
        assert not summed_readout, "training-only additivity probe is not supported"
        assert x.shape[0] == rows_per_item, "one window per forward"
        for fusion, upsample, (skip, sizes, sizes_in) in zip(model.fusions, model.upsamplers, reversed(levels)):
            out = None
            for k in range(rows_per_item):
                y = fusion._fuse(x[k:k + 1], skip)
                if out is None:   # torch.cat keeps the inputs' suggested memory format (channels_last here)
                    fmt = torch.channels_last if y.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
                    out = torch.empty((rows_per_item,) + y.shape[1:], dtype=y.dtype, device=y.device, memory_format=fmt)
                out[k:k + 1] = y
                del y
            del x
            x = upsample(out, sizes, sizes_in)
            del out
        return x
    return decode


def reset(model) -> None:
    """Remove every instance-level override (back to upstream code); dtype changes are not undone."""
    model.__dict__.pop("_decode", None)
    model.bottleneck.__dict__.pop("forward", None)
    for block in model.bottleneck.blocks:
        block.__dict__.pop("forward", None)
    for layer in model.fusions:
        layer.__dict__.pop("forward", None)


def apply(model, profile: tp.Union[str, Profile]) -> Profile:
    prof = PROFILES[profile] if isinstance(profile, str) else profile
    reset(model)
    if prof.attn is not None or prof.mlp is not None:
        for block in model.bottleneck.blocks:
            block.forward = _axial_forward(block, prof)
    if prof.fusion is not None:
        for layer in model.fusions:
            layer.forward = _fusion_forward(layer, prof.fusion)
    if prof.demix_lean:
        model.bottleneck.forward = _lean_bottleneck(model.bottleneck, prof)
    if prof.decoder_per_slot:
        model._decode = _decode_per_slot(model)
    if prof.decoder_no_repeat:
        model._decode = _decode_no_repeat(model)
    if prof.frozen:
        model.requires_grad_(False)
    if prof.weight_bf16:
        for mod in model.modules():
            if isinstance(mod, AUTOCAST_WEIGHT_MODULES):
                mod.to(torch.bfloat16)
    return prof
