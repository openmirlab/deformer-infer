"""Resolver, integrity and access errors (no network: hf calls are faked)."""
import hashlib
import json

import pytest

from deformer_infer import download
from deformer_infer.checkpoints import get_checkpoint


def test_cache_root_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv(download.CACHE_ENV, str(tmp_path / "env"))
    assert download.cache_root() == tmp_path / "env"
    assert download.cache_root(tmp_path / "arg") == tmp_path / "arg"
    assert download.cache_root("rel").is_absolute()
    monkeypatch.delenv(download.CACHE_ENV)
    assert download.cache_root() == download.DEFAULT_CACHE


def test_resolve_order_and_cache_info_share_resolver(tmp_path, monkeypatch):
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *a, **k: None)
    info = download.cache_info("s", cache_dir=tmp_path)
    assert info["source"] == "missing" and not info["cached"]
    assert not (tmp_path / "hf").exists(), "status must not create directories"
    (tmp_path / "deformer_s.pt").write_bytes(b"x")
    assert download.resolve("s", cache_dir=tmp_path).source == "manual"
    assert download.cache_info("s", cache_dir=tmp_path)["source"] == "manual"
    explicit = tmp_path / "other.pt"
    explicit.write_bytes(b"y")
    assert download.resolve("s", checkpoint_path=explicit, cache_dir=tmp_path).source == "explicit"

    calls = []
    real = download.resolve
    monkeypatch.setattr(download, "resolve", lambda *a, **k: calls.append(1) or real(*a, **k))
    download.cache_info("s", cache_dir=tmp_path)
    assert calls, "cache_info must call the shared resolver"


def test_manual_file_with_wrong_digest_is_rejected(tmp_path):
    (tmp_path / "deformer_s.pt").write_bytes(b"not the checkpoint")
    with pytest.raises(download.ChecksumMismatchError):
        download.ensure("s", cache_dir=tmp_path)


def test_verify_marker_caches_a_pass(tmp_path, monkeypatch):
    f = tmp_path / "w.pt"
    f.write_bytes(b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    download.verify(f, digest, tmp_path)
    assert json.loads((tmp_path / ".verified" / f"{digest}.json").read_text())["size"] == 3
    monkeypatch.setattr(download, "sha256_file", lambda p: pytest.fail("re-hashed an unchanged file"))
    download.verify(f, digest, tmp_path)
    f.write_bytes(b"abcd")                     # changed file -> marker no longer matches
    monkeypatch.setattr(download, "sha256_file", lambda p: "0" * 64)
    with pytest.raises(download.ChecksumMismatchError):
        download.verify(f, digest, tmp_path)


def test_explicit_path_verified_only_with_digest(tmp_path):
    f = tmp_path / "own.pt"
    f.write_bytes(b"abc")
    assert download.ensure("s", checkpoint_path=f, cache_dir=tmp_path) == f
    with pytest.raises(download.ChecksumMismatchError):
        download.ensure("s", checkpoint_path=f, checkpoint_sha256="0" * 64, cache_dir=tmp_path)
    with pytest.raises(download.CheckpointNotFoundError):
        download.ensure("s", checkpoint_path=tmp_path / "nope.pt", cache_dir=tmp_path)


def test_download_uses_pinned_revision_and_verifies(tmp_path, monkeypatch):
    ck = get_checkpoint("s")
    seen = {}

    def fake_download(repo_id, filename, **kw):
        seen.update(repo_id=repo_id, filename=filename, **kw)
        p = tmp_path / "blob.pt"
        p.write_bytes(b"payload")
        return str(p)
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *a, **k: None)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    with pytest.raises(download.ChecksumMismatchError):
        download.ensure("s", cache_dir=tmp_path, token="t")
    assert seen["revision"] == ck.revision and seen["repo_id"] == ck.repo_id and seen["token"] == "t"
    monkeypatch.setattr(download, "sha256_file", lambda p: ck.sha256)
    assert download.ensure("s", cache_dir=tmp_path).name == "blob.pt"


def test_download_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *a, **k: None)
    with pytest.raises(download.CheckpointNotFoundError, match="place the file"):
        download.ensure("s", cache_dir=tmp_path, download=False)


def test_gated_error_is_actionable(tmp_path, monkeypatch):
    from huggingface_hub.errors import GatedRepoError

    def refuse(*a, **k):
        err = GatedRepoError.__new__(GatedRepoError)   # real class, without an HTTP response object
        Exception.__init__(err, "403 gated")
        raise err
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *a, **k: None)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", refuse)
    with pytest.raises(download.CheckpointAccessError, match="hf auth login"):
        download.ensure("s", cache_dir=tmp_path)
