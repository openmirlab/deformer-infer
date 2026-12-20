"""Checkpoint registry: shipped config is valid, malformed configs fail clearly."""
import pytest

from deformer_infer.checkpoints import CheckpointConfigError, config_path, get_checkpoint, load_checkpoints


def test_shipped_config_is_packaged_and_valid():
    assert config_path().is_file()
    reg = load_checkpoints()
    assert set(reg) == {"s", "m"}
    m = reg["m"]
    assert m.filename == "deformer_m.pt" and m.size_bytes == 610106807
    assert len(m.revision) == 40 and m.revision != "main"
    assert m.url.startswith("https://huggingface.co/facebook/DeFormer/resolve/" + m.revision)
    assert m.license == "CC-BY-NC-4.0" and m.access == "public"


def test_unknown_model():
    with pytest.raises(ValueError, match="unknown model"):
        get_checkpoint("xl")


GOOD = '''[schema]
version = 1
[source]
repo_id = "a/b"
revision = "83902a636e70ac95decf9f8a9c9d1e02f7027bb1"
license = "x"
access = "gated"
provenance = "p"
updated_at = "2026-12-18"
[models.s]
display_name = "S"
filename = "s.pt"
parameters = "1M"
sha256 = "%s"
size_bytes = %s
'''


@pytest.mark.parametrize("sha,size,match", [
    ("0" * 63, "1", "sha256"), ("A" * 64, "1", "sha256"), ("0" * 64, "0", "size_bytes")])
def test_malformed_entries(tmp_path, sha, size, match):
    p = tmp_path / "c.toml"
    p.write_text(GOOD % (sha, size))
    with pytest.raises(CheckpointConfigError, match=match):
        load_checkpoints(p)


def test_floating_revision_rejected(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text((GOOD % ("0" * 64, "1")).replace("83902a636e70ac95decf9f8a9c9d1e02f7027bb1", "main"))
    with pytest.raises(CheckpointConfigError, match="revision"):
        load_checkpoints(p)


def test_good_config_parses(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text(GOOD % ("0" * 64, "1"))
    assert load_checkpoints(p)["s"].filename == "s.pt"
