"""Record golden stem digests from the upstream implementation (run on the recording GPU).

    python tools/generate_golden.py            # writes tests/fixtures/golden.json

The reference is upstream `Separator` + upstream `DeFormer` with only two
row-batching changes that were proven bit-identical to the unchunked upstream
model layer by layer and op by op (attention rows split by 32, fusion one slot
at a time; see CLAUDE.md, "Verification history"): the unchunked model does not
fit a 24 GB GPU. Nothing from the package's own execution path is used here.
Reads: deformer_infer.upstream, deformer_infer.download, tests/golden_input.py.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from golden_input import golden_mix  # noqa: E402

from deformer_infer import download  # noqa: E402
from deformer_infer.upstream.inference import Separator, load_model  # noqa: E402


def _batched_upstream(model):
    """Upstream forwards with independent rows run in smaller batches (proven identical)."""
    def axial(block):
        def forward(x):
            B, K, Fr, T, C = x.shape
            h = torch.cat([block.time_attn(c) for c in x.permute(0, 2, 1, 3, 4).reshape(B * Fr, K * T, C).split(32)])
            x = h.view(B, Fr, K, T, C).permute(0, 2, 1, 3, 4)
            h = torch.cat([block.freq_attn(c) for c in x.permute(0, 3, 1, 2, 4).reshape(B * T, K * Fr, C).split(32)])
            x = h.view(B, T, K, Fr, C).permute(0, 2, 3, 1, 4)
            return block.mlp(x)
        return forward
    for block in model.bottleneck.blocks:
        block.forward = axial(block)
    for layer in model.fusions:
        layer.forward = lambda x, skip, f=layer._fuse: torch.cat([f(a, b) for a, b in zip(x.split(1), skip.split(1))])
    return model


def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    mix, sr = golden_mix()
    p = torch.cuda.get_device_properties(0)
    out = {"env": {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                   "device": p.name, "capability": f"{p.major}.{p.minor}"},
           "input": {"sample_rate": sr, "samples": mix.shape[1], "sha256": digest(mix)}, "models": {}}
    for key in ("s", "m"):
        model = _batched_upstream(load_model(download.ensure(key), device="cuda"))
        with torch.inference_mode():
            stems = Separator(model).separate(mix, sr)
        out["models"][key] = {k: {"sha256": digest(v), "rms": float(v.pow(2).mean().sqrt())} for k, v in stems.items()}
        del model
        torch.cuda.empty_cache()
    path = ROOT / "tests" / "fixtures" / "golden.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
