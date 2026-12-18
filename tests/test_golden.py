"""Real weights on the recorded GPU stack: package profiles vs upstream golden digests.

The golden file was produced by tools/generate_golden.py from the upstream
implementation. Float digests are only valid on the recording stack, so the
test skips (with the reason) anywhere else.
"""
import hashlib
import json
from pathlib import Path

import pytest
import torch
from golden_input import golden_mix

from deformer_infer import DeFormerSession, download

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "golden.json").read_text())


def _env_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("golden digests were recorded on CUDA")
    p = torch.cuda.get_device_properties(0)
    have = {"torch": torch.__version__, "device": p.name, "capability": f"{p.major}.{p.minor}"}
    want = {k: GOLDEN["env"][k] for k in have}
    if have != want:
        pytest.skip(f"recorded on {want}, running on {have}")


def _digest(t):
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


@pytest.mark.realweights
@pytest.mark.parametrize("model", ["s", "m"])
def test_exact_profile_matches_upstream(model):
    _env_or_skip()
    if download.resolve(model).source == "missing":
        pytest.skip(f"checkpoint {model} not cached")
    mix, sr = golden_mix()
    assert _digest(mix) == GOLDEN["input"]["sha256"], "golden input changed"
    with DeFormerSession(model, profile="exact", download=False) as s:
        r = s.infer(mix, sr)
    for stem, want in GOLDEN["models"][model].items():
        assert r.stems[stem].abs().max() > 0, f"{stem} is silent: fixture too trivial"
        assert _digest(r.stems[stem]) == want["sha256"], stem


@pytest.mark.realweights
def test_lowest_profile_differs_slightly():
    _env_or_skip()
    if download.resolve("s").source == "missing":
        pytest.skip("checkpoint s not cached")
    mix, sr = golden_mix()
    with DeFormerSession("s", profile="lowest", download=False) as s:
        r = s.infer(mix, sr)
    rms = {k: v["rms"] for k, v in GOLDEN["models"]["s"].items()}
    loud = max(rms, key=rms.get)
    assert _digest(r.stems[loud]) != GOLDEN["models"]["s"][loud]["sha256"]   # documented as accuracy-affecting
    assert abs(float(r.stems[loud].pow(2).mean().sqrt()) - rms[loud]) / rms[loud] < 0.05


@pytest.mark.realweights
@pytest.mark.parametrize("model", ["s", "m"])
def test_selected_stems_match_upstream(model):
    _env_or_skip()
    if download.resolve(model).source == "missing":
        pytest.skip(f"checkpoint {model} not cached")
    mix, sr = golden_mix()
    wanted = ["vocals", "wind", "keys"]
    with DeFormerSession(model, profile="exact", download=False) as s:
        r = s.infer(mix, sr, stems=wanted)
    assert list(r.stems) == ["vocals", "wind", "keys"] and r.execution["decoded_stems"] == list(r.stems)
    for stem in wanted:
        assert _digest(r.stems[stem]) == GOLDEN["models"][model][stem]["sha256"], stem
