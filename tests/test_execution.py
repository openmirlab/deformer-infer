"""Execution profiles against the upstream forward (tiny model, CPU, fp32)."""
import torch

from deformer_infer import execution
from deformer_infer.upstream.inference import load_model


def _model(path):
    return execution.prepare(load_model(path, "cpu"), torch.device("cpu"), "bf16", "exact")


def test_profiles_match_upstream_forward(tiny_checkpoint, mix_44k):
    model = _model(tiny_checkpoint)
    win = mix_44k[0][:, :model.cfg.segment_samples].unsqueeze(0)
    with torch.inference_mode():
        ref = model(win)                        # upstream DeFormer.forward
        for profile in execution.PROFILES:
            out = execution.forward(model, win, profile=profile, precision="bf16")
            assert out.shape == ref.shape
            # Bit-identity is a property of the recorded GPU stack (tests/test_golden.py);
            # on CPU the profiles must agree to float rounding.
            assert torch.allclose(out, ref, rtol=1e-4, atol=1e-6), profile


def test_reference_profile_is_upstream(tiny_checkpoint, mix_44k):
    model = _model(tiny_checkpoint)
    win = mix_44k[0][:, :model.cfg.segment_samples].unsqueeze(0)
    with torch.inference_mode():
        assert torch.equal(execution.forward(model, win, profile="reference"), model(win))


def test_fp32_restores_tf32_flags(tiny_checkpoint, mix_44k):
    model = _model(tiny_checkpoint)
    win = mix_44k[0][:, :model.cfg.segment_samples].unsqueeze(0)
    before = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    with torch.inference_mode():
        execution.forward(model, win, precision="fp32")
    assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == before


def test_prepare_freezes_and_keeps_cpu_weights_fp32(tiny_checkpoint):
    model = _model(tiny_checkpoint)
    assert not any(p.requires_grad for p in model.parameters())
    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_selective_decoding_keeps_requested_stems_unchanged(tiny_checkpoint, mix_44k):
    model = _model(tiny_checkpoint)
    win = mix_44k[0][:, :model.cfg.segment_samples].unsqueeze(0)
    keep = [2, 8]
    with torch.inference_mode():
        for profile in ("exact", "lowest"):
            full = execution.forward(model, win, profile=profile)
            part = execution.forward(model, win, profile=profile, slots=keep)
            assert torch.equal(part[:, keep], full[:, keep]), profile
            others = [k for k in range(model.n_slots) if k not in keep]
            assert torch.count_nonzero(part[:, others]) == 0


def test_selective_decoding_skips_unrequested_fusions(tiny_checkpoint, mix_44k):
    model = _model(tiny_checkpoint)
    win = mix_44k[0][:, :model.cfg.segment_samples].unsqueeze(0)
    calls = []
    for fusion in model.fusions:
        real = fusion._fuse
        fusion._fuse = lambda x, skip, real=real: calls.append(1) or real(x, skip)
    with torch.inference_mode():
        execution.forward(model, win, slots=[0])
    assert len(calls) == len(model.fusions), "one fusion call per decoder level for one stem"
