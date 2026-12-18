"""Machine-readable declaration of what deformer-infer returns (no weights needed).

Follows the OpenMIRLab result-interpretation contract: task meaning (stems,
units, clock), model/profile facts (window geometry, precision, accuracy class)
and the execution evidence carried on each result (`DeFormerResult.execution`).
Reads: upstream.model (SLOT_NAMES), execution (profiles), checkpoints.
"""
from __future__ import annotations

import copy

from .execution import ACCURACY, PRECISIONS, PROFILES
from .upstream.model import SLOT_NAMES

SEMANTICS_VERSION = 1

_DECLARATION = {
    "semantics_version": SEMANTICS_VERSION,
    "task": "music_source_separation",
    "scope": "whole_input",
    "stems": {
        "names": list(SLOT_NAMES),
        "order": "fixed upstream slot order; returned mappings preserve it",
        "meaning": "upstream DeFormer instrument-family slots; names are the upstream identifiers",
        "additive": "not guaranteed: stems are independent estimates and need not sum to the input",
    },
    "audio": {
        "units": "linear PCM, float32, full scale = 1.0; values may exceed 1.0",
        "channels": "always 2 (stereo); a mono input is duplicated to stereo before separation",
        "sample_rate": "same as the input; non-44.1 kHz input is resampled to 44.1 kHz for the model "
                       "(torchaudio.functional.resample) and each stem is resampled back",
        "clock": "input-file sample clock: stem sample n corresponds to input sample n",
        "length": "equal to the input length in samples",
        "alignment_evidence": "upstream overlap-add places every window at its input offset; "
                              "tests/test_semantics.py checks length, rate and an impulse position",
    },
    "windowing": {
        "window_samples_at_44100": 176400,
        "overlap_default": 0.5,
        "weights": "Hann (periodic) floored at 1e-2, divided by the realised weight sum",
        "short_input": "zero-padded to one window, output trimmed to the input length",
        "last_window": "flush with the end of the input",
    },
    "models": {"s": "DeFormer-S (46.0M parameters)", "m": "DeFormer-M (152.5M parameters)"},
    "precision": {
        "options": list(PRECISIONS),
        "bf16": "upstream release behaviour: bf16 autocast between fp32 STFT and iSTFT on CUDA; "
                "CPU runs fp32 (upstream only autocasts on CUDA)",
        "fp32": "fp32 end to end with TF32 disabled; median ~0.75% relative RMS from bf16, "
                "much larger on very quiet stems; not claimed to separate better",
    },
    "profiles": {p: ACCURACY[p] for p in PROFILES},
}


def semantics() -> dict:
    """A copy of the declaration (JSON-serializable)."""
    return copy.deepcopy(_DECLARATION)
