"""`deformer-infer` command line: separate files into per-stem audio files.

    deformer-infer song.wav -o separated/ --model m --format flac24
Writes OUT/<input stem>/<stem>.<ext>. Runs every input through one loaded session and
streams the stems to disk, so host RAM does not grow with input length.
Reads: session, audio (FORMATS), execution (PROFILES, PRECISIONS), download, upstream SLOT_NAMES.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .audio import FORMATS
from .execution import PRECISIONS, PROFILES
from .upstream.model import SLOT_NAMES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="deformer-infer", description="DeFormer 12-stem music source separation "
                                "(weights CC BY-NC 4.0, non-commercial).")
    p.add_argument("inputs", nargs="*", type=Path, help="audio files")
    p.add_argument("-o", "--out", type=Path, default=Path("separated"), help="output directory")
    p.add_argument("--model", default="m", help="checkpoint key: s or m (default m)")
    p.add_argument("--stems", help=f"comma-separated subset of: {','.join(SLOT_NAMES)}")
    p.add_argument("--format", default="wav_float32", choices=sorted(FORMATS))
    p.add_argument("--gain-db", type=float, default=0.0, help="gain applied before writing (use <0 for FLAC headroom)")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    p.add_argument("--precision", default="bf16", choices=PRECISIONS)
    p.add_argument("--profile", default="exact", choices=PROFILES)
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--checkpoint", type=Path, help="explicit checkpoint file (skips the registry)")
    p.add_argument("--hf-token", help="Hugging Face token, needed only if the weights are gated "
                   "(else HF_TOKEN / hf auth login)")
    p.add_argument("--download-only", action="store_true", help="fetch and verify the checkpoint, then exit")
    p.add_argument("--cache-info", action="store_true", help="print where the checkpoint resolves, then exit")
    p.add_argument("--version", action="version", version=f"deformer-infer {__version__}")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    from . import download
    from .session import DeFormerSession, check_stems
    ck = dict(checkpoint_path=a.checkpoint, cache_dir=a.cache_dir)
    if a.cache_info:
        print(json.dumps(download.cache_info(a.model, **ck), indent=1))
        return 0
    if a.download_only:
        print(download.ensure(a.model, token=a.hf_token, **ck))
        return 0
    if not a.inputs:
        build_parser().error("no input files")
    stems = check_stems(a.stems.split(",")) if a.stems else None
    missing = [str(p) for p in a.inputs if not p.is_file()]
    if missing:
        build_parser().error(f"input not found: {', '.join(missing)}")
    with DeFormerSession(a.model, device=a.device, precision=a.precision, profile=a.profile,
                         overlap=a.overlap, token=a.hf_token, **ck) as session:
        for path in a.inputs:
            result = session.separate_to_files(path, a.out / path.stem, stems=stems, fmt=a.format,
                                               gain_db=a.gain_db)
            written, ex = result.paths, result.execution
            print(f"{path} -> {a.out / path.stem} ({len(written)} stems, {ex['seconds']:.1f}s, "
                  f"RTF {ex['real_time_factor']:.2f}, {ex['profile']}/{ex['precision']})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
