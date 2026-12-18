"""Import smoke: version, public symbols and stem names."""
import deformer_infer
from deformer_infer.__about__ import __version__


def test_version_single_source():
    assert deformer_infer.__version__ == __version__


def test_public_api():
    for name in ["separate", "DeFormerSession", "DeFormerResult", "semantics", "STEMS", "cache_info",
                 "available_models", "DeFormer", "DeFormerConfig"]:
        assert hasattr(deformer_infer, name), name
    assert deformer_infer.STEMS == ("drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
                                    "wind", "pitched_perc", "keys", "sitar", "sfx", "strings")
