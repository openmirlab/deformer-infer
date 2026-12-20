"""deformer-infer: memory-efficient, inference-only DeFormer music source separation.

    from deformer_infer import DeFormerSession

    with DeFormerSession("m") as session:          # downloads + verifies weights once
        session.infer("song.wav").save("separated/song")

Weights are CC BY-NC 4.0 (non-commercial), downloaded from Hugging Face and SHA-256 verified.
Reads: __about__, api, session, semantics, memory, checkpoints, download, upstream.
"""
from .__about__ import __version__
from .api import separate
from .checkpoints import Checkpoint, available_models, get_checkpoint, load_checkpoints
from .download import CheckpointAccessError, CheckpointNotFoundError, ChecksumMismatchError, cache_info
from .memory import DeFormerOutOfMemoryError
from .semantics import semantics
from .session import DeFormerFileResult, DeFormerResult, DeFormerSession
from .upstream.model import SLOT_NAMES, DeFormer, DeFormerConfig

STEMS = tuple(SLOT_NAMES)

__all__ = ["__version__", "separate", "DeFormerSession", "DeFormerResult", "DeFormerFileResult", "semantics", "STEMS",
           "Checkpoint", "available_models", "get_checkpoint", "load_checkpoints", "cache_info",
           "CheckpointAccessError", "ChecksumMismatchError", "CheckpointNotFoundError", "DeFormerOutOfMemoryError",
           "DeFormer", "DeFormerConfig", "SLOT_NAMES"]
