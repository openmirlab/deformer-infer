"""Network: every configured artifact still resolves at the pinned revision with the recorded digest."""
import pytest

from deformer_infer.checkpoints import load_checkpoints


@pytest.mark.network
@pytest.mark.parametrize("key", sorted(load_checkpoints()))
def test_pinned_artifact_metadata(key):
    from huggingface_hub import HfApi
    ck = load_checkpoints()[key]
    info = HfApi().model_info(ck.repo_id, revision=ck.revision, files_metadata=True)
    files = {s.rfilename: s for s in info.siblings}
    assert ck.filename in files
    sib = files[ck.filename]
    assert sib.size == ck.size_bytes and sib.lfs and sib.lfs.sha256 == ck.sha256
