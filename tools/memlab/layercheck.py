"""Layer-level closure proof for execution-shape profiles.

The unmodified model does not fit a 24 GB GPU, so whole-model upstream outputs
cannot be recorded here. Instead: run the model under a profile that fits,
capture the real input of every De-Mix block and fusion layer, then rerun each
layer alone both unchunked (upstream code) and chunked (profile) under the same
bf16 autocast and compare. Every layer bit-identical => the composed model is
bit-identical to upstream on this stack, since the forward is deterministic.

    python -m tools.memlab.layercheck --model s --run-profile A_fusion3 --check-profile A_fusion3
Reads: tools.memlab.{upstream,variants,corpus,metrics,env}, torch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import corpus, env, upstream, variants


def _diff(ref: torch.Tensor, cand: torch.Tensor):
    """(max_abs, rel_rms) in bounded memory: float64 per dim-0 slice, never a whole-tensor copy."""
    mx, num, den = 0.0, 0.0, 0.0
    for r, c in zip(ref.split(1), cand.split(1)):
        d = c.double() - r.double()
        mx = max(mx, float(d.abs().max()))
        num += float(d.pow(2).sum())
        den += float(r.double().pow(2).sum())
    return mx, (num / den) ** 0.5 if den else float("nan")


def _layers(model):
    return ([(f"demix{i}", b) for i, b in enumerate(model.bottleneck.blocks)]
            + [(f"fusion{i}", f) for i, f in enumerate(model.fusions)])


def capture(model, win):
    """Run one window; return {layer: (args on CPU)}."""
    store, hooks = {}, []
    for name, mod in _layers(model):
        hooks.append(mod.register_forward_pre_hook(
            lambda m, args, name=name: store.__setitem__(name, tuple(a.detach().cpu() for a in args))))
    with torch.inference_mode():
        model(win)
    for h in hooks:
        h.remove()
    return store


def run_layer(model, name, args, profile, device):
    variants.apply(model, profile)
    mod = dict(_layers(model))[name]
    env.reset_peaks()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        try:
            out = mod(*(a.to(device) for a in args))
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            return None, env.gpu_peaks_gb()
    out = out.cpu()
    torch.cuda.empty_cache()
    return out, env.gpu_peaks_gb()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["s", "m"], required=True)
    p.add_argument("--run-profile", required=True, help="profile that fits, used to capture inputs")
    p.add_argument("--check-profile", required=True, help="profile whose layers are compared to upstream")
    p.add_argument("--ref-profile", default="upstream")
    p.add_argument("--input", default="song")
    p.add_argument("--json")
    a = p.parse_args()
    model = upstream.load(a.model, "cuda")
    win = next(w for n, s, w in corpus.windows(3) if n == a.input and s > 0).unsqueeze(0).cuda()
    variants.apply(model, a.run_profile)
    store = capture(model, win)
    rows = []
    for name, args in store.items():
        ref, rp = run_layer(model, name, args, a.ref_profile, "cuda")
        cand, cp = run_layer(model, name, args, a.check_profile, "cuda")
        row = {"layer": name, "ref_peak_gb": rp.get("peak_allocated_gb"), "cand_peak_gb": cp.get("peak_allocated_gb")}
        if ref is None or cand is None:
            row["status"] = "ref_oom" if ref is None else "cand_oom"
        else:
            same = torch.equal(ref, cand)
            mx, rr = (0.0, 0.0) if same else _diff(ref, cand)
            row.update(status="identical" if same else "differs", max_abs=mx, rel_rms=rr)
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = {"model": a.model, "run_profile": a.run_profile, "check_profile": a.check_profile,
           "ref_profile": a.ref_profile, "input": a.input, "layers": rows,
           "all_identical": all(r["status"] == "identical" for r in rows), "env": env.record()}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1))
    print("ALL IDENTICAL" if out["all_identical"] else "NOT ALL IDENTICAL")



# ---------------------------------------------------------------- op-level proof for layers too big to run whole
REDUCING = (torch.nn.Linear, torch.nn.LayerNorm)


def opcheck(model, layer, args, profile, only, device="cuda"):
    """Run `layer` chunked, record every reducing op's per-chunk (input, output), then run each op
    once on the dim-0 concatenation of its chunk inputs and compare. Elementwise ops are
    batch-invariant by construction; reductions (GEMM, norms, SDPA) are what this tests.
    Valid for fusion layers, whose every intermediate is slot-major on dim 0.
    `only` names the one op recorded per pass, which bounds host RAM to that op's tensors."""
    import torch.nn.functional as F
    from deformer.model.layers import RMSNorm
    variants.apply(model, profile)
    rec, hooks = {}, []
    for name, mod in layer.named_modules():
        if name == only and isinstance(mod, REDUCING + (RMSNorm,)):
            rec[name] = (mod, [], [])

            def hook(m, a, o, name=name):
                rec[name][1].append(a[0].detach().cpu())
                rec[name][2].append(o.detach().cpu())
            hooks.append(mod.register_forward_hook(hook))
    sdpa = F.scaled_dot_product_attention
    sd = []

    def spy(q, k, v, *rest, **kw):
        o = sdpa(q, k, v, *rest, **kw)
        sd.append(((q.detach().cpu(), k.detach().cpu(), v.detach().cpu()), o.detach().cpu()))
        return o
    if only == "sdpa":
        F.scaled_dot_product_attention = spy
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            layer(*(a.to(device) for a in args))
    finally:
        F.scaled_dot_product_attention = sdpa
        for h in hooks:
            h.remove()
    rows = []

    def check(name, fn, inputs, outputs):
        full_in = [torch.cat(xs, 0).to(device) for xs in inputs]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            try:
                ref = fn(*full_in).cpu()
            except torch.OutOfMemoryError:
                rows.append({"op": name, "status": "ref_oom"})
                return
        del full_in
        torch.cuda.empty_cache()
        n_chunks = len(outputs)
        cand = torch.cat(outputs, 0)
        outputs.clear()
        same = torch.equal(ref, cand)
        rows.append({"op": name, "chunks": n_chunks, "shape": list(ref.shape), "dtype": str(ref.dtype),
                     "status": "identical" if same else "differs",
                     "max_abs": 0.0 if same else _diff(ref, cand)[0]})
        print(json.dumps(rows[-1]), flush=True)
    for name, (mod, ins, outs) in rec.items():
        # A module called more than once per chunk (none in fusion today) would break pairing.
        check(name, mod, [ins], outs)
    if only == "sdpa":
        check("sdpa", sdpa, [[c[0][i] for c in sd] for i in range(3)], [c[1] for c in sd])
    return rows, len(sd)


def main_ops():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["s", "m"], required=True)
    p.add_argument("--run-profile", required=True)
    p.add_argument("--check-profile", required=True)
    p.add_argument("--layer", default="fusion1")
    p.add_argument("--input", default="song")
    p.add_argument("--json")
    a = p.parse_args()
    model = upstream.load(a.model, "cuda")
    win = next(w for n, s, w in corpus.windows(3) if n == a.input and s > 0).unsqueeze(0).cuda()
    variants.apply(model, a.run_profile)
    args = capture(model, win)[a.layer]
    layer = dict(_layers(model))[a.layer]
    from deformer.model.layers import RMSNorm
    names = [n for n, m in layer.named_modules() if isinstance(m, REDUCING + (RMSNorm,))] + ["sdpa"]
    rows, n = [], 0
    for op in names:
        r, calls = opcheck(model, layer, args, a.check_profile, op)
        rows += r
        n = max(n, calls)
    out = {"model": a.model, "layer": a.layer, "check_profile": a.check_profile, "ops": rows,
           "sdpa_calls": n, "all_identical": all(r["status"] == "identical" for r in rows), "env": env.record()}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1))
    print("ALL OPS IDENTICAL" if out["all_identical"] else "NOT ALL IDENTICAL")


if __name__ == "__main__":
    import sys
    if "--ops" in sys.argv:
        sys.argv.remove("--ops")
        main_ops()
    else:
        main()
