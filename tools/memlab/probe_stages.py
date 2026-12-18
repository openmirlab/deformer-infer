"""Per-stage peak memory of one window: where does each profile's peak sit?

Hooks every encoder level, the De-Mix bottleneck, each fusion layer and each
up-sampler; reports the allocator peak reached inside each (max over calls).
Reads: tools.memlab.{upstream,variants,corpus,env}, torch.
"""
import sys
import torch
from . import corpus, upstream, variants

model_name, profiles = sys.argv[1], sys.argv[2:3]  # one profile per process: clean baseline
win = next(w for n, s, w in corpus.windows(3) if n == next(iter(corpus.songs())) and s > 0).unsqueeze(0)
for prof in profiles:
    model = upstream.load(model_name, "cuda")
    variants.apply(model, prof)
    stages = ([(f"enc{i}", m) for i, m in enumerate(model.encoder)] + [("demix", model.bottleneck)]
              + [(f"fusion{i}", m) for i, m in enumerate(model.fusions)]
              + [(f"up{i}", m) for i, m in enumerate(model.upsamplers)])
    peaks = {}
    for name, mod in stages:
        mod.register_forward_pre_hook(lambda m, a: torch.cuda.reset_peak_memory_stats())
        mod.register_forward_hook(lambda m, a, o, name=name: peaks.__setitem__(
            name, max(peaks.get(name, 0), torch.cuda.max_memory_allocated() / 1e9)))
    weights = torch.cuda.memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        model(win.cuda())
    print(f"{prof:20s} weights {weights:.2f} | " + " ".join(f"{k} {v:.2f}" for k, v in peaks.items()), flush=True)
    del model
    torch.cuda.empty_cache()
