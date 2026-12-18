"""Memory-lab CLI: run windows, compare runs, benchmark load/inference.

    python -m tools.memlab.run windows --model m --profile B_attn32_fusion1 --out runs/m/bf16/B
    python -m tools.memlab.run compare runs/m/bf16/B runs/m/bf16/C
    python -m tools.memlab.run bench --model m --profile B_attn32_fusion1

`windows` saves each window's fp32 stems plus per-window memory/time to a run
directory; `compare` reports metrics.compare over the shared windows;
`bench` measures cold load, warm window latency and full-song RTF.
Reads: tools.memlab.{upstream,variants,corpus,metrics,env}, torch.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from . import corpus, env, metrics, upstream, variants


def _prepare(model_name: str, profile: str, precision: str, device: str):
    t0 = time.perf_counter()
    model = upstream.load(model_name, device)
    env.sync()
    load_s = time.perf_counter() - t0
    variants.apply(model, profile)
    upstream.set_precision(model, precision)
    return model, load_s


def cmd_windows(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, load_s = _prepare(a.model, a.profile, a.precision, a.device)
    names = list(model.cfg.sources)
    rows = []
    for name, start, win in corpus.windows(a.windows):
        path = out / name / f"{start}.pt"
        env.reset_peaks()
        env.sync()
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                y = model(win.unsqueeze(0).to(a.device)).float().cpu()[0]
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"input": name, "start": start, "oom": True})
            print(f"{name}@{start}: OOM", flush=True)
            if a.stop_on_oom:
                break
            continue
        env.sync()
        row = {"input": name, "start": start, "seconds": time.perf_counter() - t0, **env.gpu_peaks_gb()}
        rows.append(row)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(y, path)
        torch.save(win, out / name / f"{start}.mix.pt")
        print(f"{name}@{start}: {row['seconds']:.2f}s {row.get('peak_allocated_gb', 0):.2f}GB", flush=True)
    meta = {"model": a.model, "profile": a.profile, "precision": a.precision, "device": a.device,
            "upstream_commit": upstream.upstream_commit(), "sources": names, "load_seconds": load_s,
            "nvml_process_gb_end": env.nvml_process_gb(), "peak_rss_gb": env.peak_rss_gb(),
            "env": env.record(), "windows": rows}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def cmd_compare(a):
    ref, cand = Path(a.ref), Path(a.cand)
    names = json.loads((ref / "meta.json").read_text())["sources"]
    per_window, worst = [], {}
    for f in sorted(ref.glob("*/*.pt")):
        if f.name.endswith(".mix.pt"):
            continue
        g = cand / f.parent.name / f.name
        if not g.exists():
            continue
        mix = torch.load(f.with_name(f.stem + ".mix.pt"), weights_only=True)
        m = metrics.compare(torch.load(f, weights_only=True), torch.load(g, weights_only=True), mix, names)
        per_window.append({"input": f.parent.name, "start": int(f.stem), **m})
        for k, s in m["stems"].items():
            w = worst.setdefault(k, {"windows": 0, "identical": 0, "near_silent": 0,
                                     "max_rel_rms_stem": 0.0, "max_rel_rms_mix": 0.0, "min_si_sdr_db": float("inf")})
            w["windows"] += 1
            w["identical"] += s["identical"]
            w["near_silent"] += s["near_silent"]
            w["max_rel_rms_mix"] = max(w["max_rel_rms_mix"], s["rel_rms_mix"])
            if not s["near_silent"]:
                w["max_rel_rms_stem"] = max(w["max_rel_rms_stem"], s["rel_rms_stem"])
                w["min_si_sdr_db"] = min(w["min_si_sdr_db"], s["si_sdr_db"])
    agg = [w["aggregate_rel_rms"] for w in per_window]
    summary = {"ref": str(ref), "cand": str(cand), "windows": len(per_window),
               "all_identical": all(w["identical"] for w in per_window),
               "aggregate_rel_rms_median": statistics.median(agg) if agg else None,
               "aggregate_rel_rms_max": max(agg) if agg else None, "stems": worst}
    if a.json:
        Path(a.json).write_text(json.dumps({"summary": summary, "per_window": per_window}, indent=1))
    print(json.dumps(summary, indent=1))


def cmd_bench(a):
    others_start = env.gpu_processes() if a.device.startswith("cuda") else []
    t0 = time.perf_counter()
    model, load_s = _prepare(a.model, a.profile, a.precision, a.device)
    cold = {"process_to_ready_s": time.perf_counter() - t0, "load_model_s": load_s}
    win = next(w for n, s, w in corpus.windows(3) if s > 0).unsqueeze(0).to(a.device)
    lat, peaks = [], None
    for i in range(a.repeats + 1):
        env.reset_peaks()
        env.sync()
        t = time.perf_counter()
        with torch.inference_mode():
            model(win)
        env.sync()
        (lat.append(time.perf_counter() - t) if i else cold.__setitem__("first_window_s", time.perf_counter() - t))
        peaks = env.gpu_peaks_gb()
    song = corpus.load_song(corpus.songs()[next(iter(corpus.songs()))])
    full = None
    if a.song:
        sep = upstream.Separator(model)
        env.reset_peaks()
        env.sync()
        t = time.perf_counter()
        sep.separate_tensor(song)
        env.sync()
        full = time.perf_counter() - t
        peaks = {**(peaks or {}), **{"song_" + k: v for k, v in env.gpu_peaks_gb().items()}}
    out = {"model": a.model, "profile": a.profile, "precision": a.precision, "device": a.device, **cold,
           "warm_window_s_median": statistics.median(lat), "warm_window_s_min": min(lat),
           "warm_window_s_max": max(lat), "repeats": a.repeats, **(peaks or {}),
           "nvml_process_gb": env.nvml_process_gb(), "peak_rss_gb": env.peak_rss_gb(),
           "song_seconds": song.shape[-1] / corpus.SR, "song_wall_s": full,
           "rtf": full / (song.shape[-1] / corpus.SR) if full else None,
           "other_gpu_processes_start": others_start,
           "other_gpu_processes_end": env.gpu_processes() if a.device.startswith("cuda") else [],
           "env": env.record()}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "env"}, indent=1))


def main():
    p = argparse.ArgumentParser(prog="memlab")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("windows", "bench"):
        s = sub.add_parser(name)
        s.add_argument("--model", choices=["s", "m"], required=True)
        s.add_argument("--profile", choices=sorted(variants.PROFILES), default="upstream")
        s.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
        s.add_argument("--device", default="cuda")
        s.add_argument("--json")
    w = sub.choices["windows"]
    w.add_argument("--out", required=True)
    w.add_argument("--windows", type=int, default=8, help="windows per song (0 = all)")
    w.add_argument("--stop-on-oom", action="store_true")
    sub.choices["bench"].add_argument("--repeats", type=int, default=5)
    sub.choices["bench"].add_argument("--song", action="store_true", help="also time the full song through upstream Separator")
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("cand")
    c.add_argument("--json")
    a = p.parse_args()
    {"windows": cmd_windows, "compare": cmd_compare, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
