"""Numerical comparison of separated stems against a reference (single owner).

All numbers are relative to scale (article 2): per-stem relative RMS against
the reference stem and against the mixture, SI-SDR of candidate vs reference,
and a bit-identity flag. Stems quieter than SILENCE_DB below the mixture are
flagged so near-silence never reads as agreement or as a huge ratio.
Reads: numpy, torch.
"""
from __future__ import annotations

import math
import typing as tp

import torch

SILENCE_DB = -60.0  # stem RMS this far below the mixture RMS counts as near-silent


def _rms(x: torch.Tensor) -> float:
    return float(x.double().pow(2).mean().sqrt())


def _db(ratio: float) -> float:
    return 20 * math.log10(ratio) if ratio > 0 else -math.inf


def si_sdr(est: torch.Tensor, ref: torch.Tensor) -> float:
    est, ref = est.double().flatten(), ref.double().flatten()
    denom = ref.dot(ref)
    if denom == 0:
        return math.nan
    target = (est.dot(ref) / denom) * ref
    noise = est - target
    nn_ = noise.dot(noise)
    return math.inf if nn_ == 0 else float(10 * torch.log10(target.dot(target) / nn_))


def compare(ref: torch.Tensor, cand: torch.Tensor, mix: torch.Tensor,
            names: tp.Sequence[str]) -> tp.Dict[str, tp.Any]:
    """ref/cand [K, C, L], mix [C, L] -> per-stem and aggregate metrics."""
    assert ref.shape == cand.shape, (ref.shape, cand.shape)
    mix_rms = _rms(mix)
    stems, num, den = {}, 0.0, 0.0
    for k, name in enumerate(names):
        r, c = ref[k], cand[k]
        d = (c.double() - r.double())
        r_rms, d_rms = _rms(r), _rms(d)
        num += float(d.pow(2).sum())
        den += float(r.double().pow(2).sum())
        stems[name] = {
            "identical": bool(torch.equal(r, c)),
            "max_abs": float(d.abs().max()),
            "ref_db_vs_mix": _db(r_rms / mix_rms) if mix_rms > 0 else math.nan,
            "near_silent": mix_rms > 0 and _db(r_rms / mix_rms) < SILENCE_DB,
            "rel_rms_stem": d_rms / r_rms if r_rms > 0 else (0.0 if d_rms == 0 else math.inf),
            "rel_rms_mix": d_rms / mix_rms if mix_rms > 0 else math.nan,
            "si_sdr_db": si_sdr(c, r),
        }
    return {
        "identical": all(s["identical"] for s in stems.values()),
        "aggregate_rel_rms": math.sqrt(num / den) if den > 0 else math.nan,
        "stems": stems,
    }
