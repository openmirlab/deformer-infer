"""One-shot facade: separate() builds a session, runs one input and closes it.

Use DeFormerSession directly to separate several inputs without reloading the
model; separate() always pays the load cost and keeps nothing afterwards.
Reads: session (DeFormerSession, DeFormerResult), audio (AudioInput).
"""
from __future__ import annotations

import typing as tp

from .audio import AudioInput
from .session import DeFormerResult, DeFormerSession, check_stems


def separate(audio: AudioInput, sample_rate: tp.Optional[int] = None, *, model: str = "m",
             stems: tp.Optional[tp.Sequence[str]] = None, **session_options) -> DeFormerResult:
    """Separate one input into stems; options are those of DeFormerSession."""
    check_stems(stems)                      # fail before the model is loaded
    with DeFormerSession(model, **session_options) as session:
        return session.infer(audio, sample_rate, stems=stems)
