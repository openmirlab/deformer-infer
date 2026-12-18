"""The vendored upstream subset stays byte-identical to facebookresearch/DeFormer@UPSTREAM_COMMIT."""
import hashlib
from pathlib import Path

import deformer_infer.upstream as up

EXPECTED = {  # sha256 of each file at UPSTREAM_COMMIT (git show <commit>:deformer/...)
    "inference.py": "1839de9bf862427d175b2c88853d9eaaec8729d169bf59d17fafb17dbee784d1",
    "model/__init__.py": "e24ae6a9c90508aa5645617413bc29964c8ddbd36c34aec653598fdfff3b3b26",
    "model/blocks.py": "c54d0f99d6a840efecd2193df3fcd00cae3a908691a28bf823534f978f160288",
    "model/deformer.py": "e4e575d8d096bbd3f0b94f3a649c2fb51c6a4da7a58e7f9dac36cec4bde25bf6",
    "model/layers.py": "d99000a01507137754b5301ccdd1581714fd31c1e869dd679d1b3e042498423b",
    "model/sparse.py": "bc08abcebc98ff9f89b0967b67b85df05e4bcb627c4a32a97317a367ebac715f",
}


def test_upstream_files_are_verbatim():
    root = Path(up.__file__).parent
    shipped = {str(p.relative_to(root)) for p in root.rglob("*.py")} - {"__init__.py"}
    assert shipped == set(EXPECTED), "an upstream file was added or removed"
    for rel, digest in EXPECTED.items():
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == digest, rel


def test_no_training_surface_shipped():
    root = Path(up.__file__).parents[1]
    text = "\n".join(p.read_text() for p in root.rglob("*.py"))
    for word in ("wandb", "omegaconf", "museval", "optimizer.step", "DataLoader"):
        assert word not in text, word
