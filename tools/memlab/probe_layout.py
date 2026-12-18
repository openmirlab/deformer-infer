"""One-window probe: does C's drift come from the MLP output's memory layout?

Runs profiles on one real window and reports bit-identity against A_fusion3,
plus the strides each block returns under upstream code and under C.
Reads: tools.memlab.{upstream,variants,corpus}, torch.
"""
import sys
import torch
from . import corpus, upstream, variants

model = upstream.load(sys.argv[1] if len(sys.argv) > 1 else "m", "cuda")
win = next(w for n, s, w in corpus.windows(3) if n == next(iter(corpus.songs())) and s > 0).unsqueeze(0).cuda()
outs, strides = {}, {}
for prof in ["A_fusion3", "attn6_fusion1", "C_attn6_mlp6_fusion1", "C_layout"]:
    variants.apply(model, prof)
    seen = []
    h = model.bottleneck.blocks[0].register_forward_hook(lambda m, a, o: seen.append((tuple(a[0].stride()), tuple(o.stride()))))
    with torch.inference_mode():
        outs[prof] = model(win).float().cpu()
    h.remove()
    strides[prof] = seen[0]
    torch.cuda.empty_cache()
ref = outs["A_fusion3"]
for prof, y in outs.items():
    d = (y - ref).double()
    print(f"{prof:24s} identical={torch.equal(y, ref)} rel_rms={float(d.pow(2).mean().sqrt() / ref.double().pow(2).mean().sqrt()):.3e} block0 in/out strides={strides[prof]}")
