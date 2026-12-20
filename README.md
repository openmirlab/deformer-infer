# deformer-infer

> **Installation:** `pip install "deformer-infer @ git+https://github.com/openmirlab/deformer-infer.git"`
> OpenMIRLab distributes through GitHub; there is no PyPI release.

**Memory-efficient, inference-only packaging of Meta's DeFormer 12-stem music source separation.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.6+](https://img.shields.io/badge/PyTorch-2.6+-red.svg)](https://pytorch.org/)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)

> **Non-commercial only.** DeFormer's code and weights are licensed CC BY-NC 4.0 by
> Meta Platforms, Inc. This package inherits that licence. Commercial use needs
> separate permission from the rights holder.

## Why this exists

[DeFormer](https://github.com/facebookresearch/DeFormer) (Or Tal and Yossi Adi,
Meta) separates a stereo mix into 12 instrument-family stems: drums, bass,
vocals, piano, acoustic guitar, electric guitar, wind, pitched percussion, keys,
sitar, sound effects and strings. Its release was evaluated on 80 GB H100 GPUs,
and its reference inference code does not fit a 24 GB consumer GPU: on an RTX
4090 even the smaller DeFormer-S runs out of memory on a single 4-second window,
because the decoder runs all 12 stems at full frequency resolution as one batch.

deformer-infer reprovides the inference path as an installable package and runs
the same network in about 5 GB. The model code is the upstream code, byte for
byte; what changes is how the model's independent rows are batched and when
buffers are freed. The default `exact` profile is bit-identical to the upstream
model on the recorded stack (see [Accuracy and verification](#accuracy-and-verification)).
It adds pinned, SHA-256-verified checkpoint download, a load-once session, a CLI,
and WAV or FLAC output.

## Acknowledgments

- **[DeFormer](https://github.com/facebookresearch/DeFormer)** by Or Tal and Yossi Adi, Meta Platforms, Inc.: the model, its training, the released checkpoints and the reference inference code vendored unmodified under `src/deformer_infer/upstream/`.
- **[facebook/DeFormer on Hugging Face](https://huggingface.co/facebook/DeFormer)**: Meta's host for the DeFormer-S and DeFormer-M weights, downloaded at runtime and never redistributed here.
- **[SCNet](https://arxiv.org/abs/2401.13276)** by Weinan Tong, Jiaxu Zhu, Jun Chen, Shiyin Kang, Tao Jiang, Yang Li, Zhiyong Wu and Helen Meng: DeFormer's band-split encoder and decoder layers implement SCNet's sparse down- and up-sampling, as the upstream source credits.

## Citation

If you use this package, cite DeFormer. The authors' preferred citation, copied
from the upstream `CITATION.cff` and README at the vendored commit:

```bibtex
@inproceedings{deformer2027,
  title     = {DeFormer: Latent-Based Music Source Separation Beyond Four Stems},
  author    = {Tal, Or and Adi, Yossi},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.27220}
}
```

The preprint is [arXiv:2612.27220](https://arxiv.org/abs/2612.27220) (v1, 16 Dec
2026). If you also rely on the band-split layers, cite SCNet
([arXiv:2401.13276](https://arxiv.org/abs/2401.13276)), accepted at ICASSP 2024.

## Features

- **12 stems** in a fixed order: `drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys, sitar, sfx, strings`.
- **About 5 GB of GPU memory** for DeFormer-M (4.3 GB for DeFormer-S) with outputs bit-identical to the upstream model.
- **DeFormer-S and DeFormer-M**, chosen with `model="s"` or `model="m"`.
- **Two precisions:** `bf16` (the upstream release behaviour, default) and `fp32` (full precision).
- **Pinned weights:** downloads from Meta's Hugging Face repository at a fixed revision, verified against recorded SHA-256 digests.
- **A load-once session** (`DeFormerSession`) and a one-shot `separate()`.
- **Selective decoding:** asking for some stems skips decoding the rest, still bit-identical (about 14% faster for one stem on DeFormer-M, 32% on DeFormer-S).
- **Output** as float32 WAV, or 16/24-bit FLAC that refuses to clip.
- **Streaming to disk** (`separate_to_files`, used by the CLI): stems are written as soon as they are final, so host RAM stays flat for hour-long inputs; the files equal `infer()` + `save()`.
- **A machine-readable result declaration** (`deformer_infer.semantics()`).

## Scope

In scope: inference for the released DeFormer-S and DeFormer-M checkpoints on
CUDA and CPU, whole-song overlap-add, checkpoint download and caching, and audio
I/O.

Out of scope, permanently:

- Training, adversarial fine-tuning, evaluation metrics, datasets and experiment tooling.
- Bundling or re-hosting the weights.
- Apple MPS and MLX backends (`device="mps"` raises an error).

The vendored upstream files are kept byte-identical, so they still contain a few
training-time branches inside the model classes: activation checkpointing that
runs only in training mode, the training-only additivity probe, and the
`export_checkpoint`, `compile_attention_blocks` and `count_parameters` helpers.
Inference never calls them. Upstream's training loop, losses, adversarial
fine-tuning, metrics, evaluation, datasets and scripts are not included.

CPU inference works, as it does upstream, but it is slow (about 140 s per
4-second window for DeFormer-S on one desktop CPU) and is not optimized.

## Install

```bash
pip install "deformer-infer @ git+https://github.com/openmirlab/deformer-infer.git"
# or with uv
uv pip install "deformer-infer @ git+https://github.com/openmirlab/deformer-infer.git"
```

The weights download from
[huggingface.co/facebook/DeFormer](https://huggingface.co/facebook/DeFormer) on first
use and are verified against pinned SHA-256 digests. The repository was gated at
release and is public since 2026-12-18; if it is gated again, accept the access form
there and log in with `hf auth login` (or set `HF_TOKEN`).

## Quick Start

```python
from deformer_infer import DeFormerSession

with DeFormerSession("m") as session:            # first use downloads and verifies the weights
    result = session.infer("song.wav")           # {stem: [2, N] float32 tensor} at the input's rate
    result.save("separated/song")                # separated/song/drums.wav, ... (float32 WAV)

    vocals_only = session.infer("other.wav", stems=["vocals", "keys"])
    vocals_only.save("separated/other", fmt="flac24", gain_db=-3.0)

    # long inputs: write stems as they are finished instead of returning them
    written = session.separate_to_files("dj_mix.wav", "separated/dj_mix", fmt="flac24", gain_db=-3.0)
    print(written.paths)                         # {stem: Path}
```

The session loads the model once and reuses it for every `infer()` call. Passing
`stems=` decodes only those stems; the shared bottleneck still runs for all 12,
because the stems attend to each other there.
`separate("song.wav")` is the one-shot form: it loads, separates and frees the
model on every call.

`infer()` returns every stem in memory, about 0.25 GB of host RAM per minute of
audio for all 12 stems. `separate_to_files()` produces the same files as
`infer()` followed by `save()` (bit for bit), but writes each part of each stem
once no later window can change it, so host RAM does not grow with input length.
For FLAC, a part that would clip stops the run, removes the partially written
files and raises with the `gain_db` needed for the loudest sample seen so far; a
louder passage later in the input can still need more attenuation. Float32 WAV
never clips.

From the command line (the CLI streams to disk with `separate_to_files`):

```bash
deformer-infer song.wav other.wav -o separated/ --model m --format flac24
deformer-infer --cache-info --model m          # where the weights resolve; nothing is downloaded
deformer-infer --download-only --model s       # fetch and verify, then exit
```

## How the memory was reduced

Upstream DeFormer folds the 12 stems and every frequency row of the
spectrogram into one large batch. As a result, a single 4-second window needs
more than a 24 GB GPU has: the first decoder fusion layer alone needs over
22.6 GB. This package changes neither the model nor its arithmetic. It changes
how the model's independent rows are grouped and when intermediate buffers are
freed. Each step below was checked to keep outputs bit-identical to upstream on
the recorded stack.

DeFormer-M, bf16, one 4-second window, peak memory allocated by PyTorch on an
RTX 4090. Each step adds to the ones above it:

| Step | What changes | Peak |
|---|---|---:|
| Unmodified upstream | — | out of memory |
| 1 | Decoder fusion layers run three stems at a time instead of all twelve | 14.8 GB |
| 2 | De-Mix attention runs in groups of 32 rows; fusion runs one stem at a time | 9.4 GB |
| 3 | Attention in 6 groups; the MLP in 6 stem groups, written back in upstream's memory layout | 7.3 GB |
| 4 | Parameters frozen, so autocast keeps no cached weight copies; Linear/Conv weights stored in bf16, the precision autocast casts them to anyway | 6.8 GB |
| 5 (`exact`) | Each attention group's input is cut from a slice instead of a full reshaped copy; every De-Mix block's input is freed as soon as it is used (24 attention groups); the decoder reads the shared encoder skip instead of copying it 12 times | **5.0 GB** |
| `lowest` (opt-in) | The whole decoder runs one stem at a time | 4.1 GB, outputs differ by a median 0.11% |

Compared with step 1, the first configuration that fits, the `exact` profile
cuts the process's GPU memory from 20.9 GB to 6.7 GB on DeFormer-M (68% less)
and from 13.9 GB to 5.9 GB on DeFormer-S (58% less). It is also slightly
faster: 3.19 s instead of 3.39 s per window, because less memory is moved.
Asking for only some stems (`stems=[...]`) skips decoding the others, still
bit-identical: one stem takes about 14% less time on DeFormer-M and 32% less on
DeFormer-S.

GPU memory does not grow with input length: songs are processed one window at
a time. Host RAM does with `infer()`, which returns all 12 stems in memory.
`separate_to_files()` (and the CLI) writes each part of each stem as soon as no
later window can change it, so it keeps only one window of results. Peak host
memory of the whole process, DeFormer-S, bf16, all 12 stems written as float32
WAV, the input tiled from one song:

| Input length | `infer()` + `save()` | `separate_to_files()` |
|---|---:|---:|
| 5 min | 4.6 GB | 2.0 GB |
| 30 min | 18.5 GB | 3.1 GB |
| 60 min | killed by the out-of-memory killer on a 62 GB machine | 4.3 GB |

Most of the streaming figure is PyTorch itself and the decoded input (about
1.3 GB per hour of stereo audio); the separation adds about 0.75 GB at every
length. Both paths take the same time, and their files are identical: all 12
stems matched bit for bit on a 270-second song with DeFormer-M at 44.1 kHz and
with DeFormer-S on the same song resampled to 48 kHz.

## Memory profiles and precision

`profile` chooses how the model is executed; `precision` chooses its arithmetic.

| `profile` | What it does | Outputs |
|---|---|---|
| `exact` (default) | Runs the model's independent rows in smaller groups and frees buffers early | Bit-identical to upstream on the recorded stack |
| `lowest` | Also runs the decoder one stem at a time | About 0.8 GB less on DeFormer-M; outputs differ from upstream by a median 0.11% (relative RMS) |
| `reference` | The upstream code path unchanged | Needs about 21 GB for DeFormer-M |

| `precision` | Meaning |
|---|---|
| `bf16` (default) | The upstream release behaviour: bf16 autocast between fp32 STFT and iSTFT on CUDA. CPU runs fp32, as upstream does. |
| `fp32` | fp32 throughout, with TF32 disabled. About 2.4 times slower. It is more precise arithmetic, not a better-trained model. |

Measured on an RTX 4090 (torch 2.9.1+cu128), one 4-second window, median of
three interleaved rounds:

| Model | Profile / precision | Peak allocated | Process GPU memory | Time per window |
|---|---|---:|---:|---:|
| DeFormer-M | upstream-equivalent reference | 14.8 GB | 20.9 GB | 3.39 s |
| DeFormer-M | `exact` / bf16 | 5.0 GB | 6.7 GB | 3.19 s |
| DeFormer-M | `lowest` / bf16 | 4.1 GB | 5.8 GB | 3.18 s |
| DeFormer-M | `exact` / fp32 | 7.2 GB | 11.1 GB | 7.60 s |
| DeFormer-S | `exact` / bf16 | 4.3 GB | 5.9 GB | 1.15 s |
| DeFormer-S | `exact` / fp32 | 6.3 GB | 10.3 GB | 2.65 s |

Windows overlap by half, so a song costs about two window-times per 4 seconds of
audio. A 270-second song took 156 s with DeFormer-S and about 430 s with
DeFormer-M. These figures come from one GPU; other GPUs need their own
measurement.

### When the GPU runs out of memory

The package never switches to a profile that changes outputs on its own. If an
allocation fails, `infer()` raises `DeFormerOutOfMemoryError` stating what the
configuration needed on the reference GPU, what is free, and what to try in
order: close other GPU processes, then options that keep outputs unchanged
(`profile="exact"`, `precision="bf16"`), then a smaller model, then
`profile="lowest"` or `device="cpu"`. The session stays loaded and usable after
the error.

## Accuracy and verification

The unmodified model does not fit a 24 GB GPU, so equality with upstream was
established in steps. Each upstream layer was rerun alone, unbatched and
batched, on real captured inputs. Where a whole layer did not fit, each matrix
multiply, normalization and attention call was checked instead. All were
bit-identical. The `exact` profile then matched that reference on every window
of four songs and two synthetic edge cases (226 windows each for S and M).

Two lessons from that work are encoded in the code. The way intermediate results
are laid out in memory changes later kernel results, so `exact` keeps upstream's
layouts. The number of row groups also matters, so the group counts are fixed to
the measured ones.

Bit-identity holds for the recorded torch/cuDNN/GPU combination. On other stacks
`exact` remains mathematically equivalent, and `tests/test_golden.py` is the
check (it skips with a reason when the stack differs).

bf16 and fp32 differ from each other by a median 0.75% relative RMS, and much
more on very quiet stems. The 0.11% difference of `lowest` is inside that
spread, but it is still reported as accuracy-affecting.

## Output and result semantics

Each stem is a `[2, N]` float32 tensor with the input's sample rate and length.
Sample *n* of every stem corresponds to sample *n* of the input. A mono input is
duplicated to stereo. Inputs that are not 44.1 kHz are resampled for the model
and each stem is resampled back. Stems are independent estimates and are not
guaranteed to sum to the input. `deformer_infer.semantics()` returns the full
declaration as JSON-serializable data. `result.execution` records the effective
model, profile, precision, device and timing.

Integer formats (`flac16`, `flac24`) raise an error instead of clipping when a
stem exceeds full scale; pass `gain_db` (for example `-3.0`) to attenuate.

## What this project will NEVER bundle

Model weights are never bundled or committed. They are downloaded at runtime from
Meta's repository and verified against `src/deformer_infer/config/checkpoints.toml`.

### Where weights live

Resolution order:

1. An explicit `checkpoint_path=` (CLI `--checkpoint`). It is verified only when `checkpoint_sha256=` is given.
2. A manually placed file in the cache root: `<cache root>/deformer_s.pt` or `<cache root>/deformer_m.pt`.
3. The Hugging Face cache inside the cache root, at the pinned revision.

The cache root is `cache_dir=` (CLI `--cache-dir`), else `$DEFORMER_INFER_CACHE_DIR`,
else `~/.cache/deformer-infer/`. `deformer-infer --cache-info` and
`session.cache_info()` report which of these applies without downloading anything.

### Auto-download

On first use the file is fetched with `huggingface_hub` from `facebook/DeFormer`
at revision `83902a636e70ac95decf9f8a9c9d1e02f7027bb1` and checked against its
SHA-256 before loading. A mismatch raises `ChecksumMismatchError`.

### Manual download (offline)

| Model | File | Size | SHA-256 |
|---|---|---:|---|
| DeFormer-S | [`deformer_s.pt`](https://huggingface.co/facebook/DeFormer/resolve/83902a636e70ac95decf9f8a9c9d1e02f7027bb1/deformer_s.pt) | 184,163,829 B | `b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718` |
| DeFormer-M | [`deformer_m.pt`](https://huggingface.co/facebook/DeFormer/resolve/83902a636e70ac95decf9f8a9c9d1e02f7027bb1/deformer_m.pt) | 610,106,807 B | `71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae` |

Download the file while logged in to an account with access, then place it in the
cache root (for example `~/.cache/deformer-infer/deformer_m.pt`). It is verified
on first load.

## Development

```bash
git clone https://github.com/openmirlab/deformer-infer.git
cd deformer-infer
uv venv && uv pip install -e ".[dev]"

uv run pytest -q                   # offline suite (network and real-weights tests deselected)
uv run pytest -q -m network        # pinned artifacts still resolve with the recorded digests
uv run pytest -q -m realweights    # golden parity with upstream; needs the checkpoints and the recorded GPU stack
uv run ruff check .
```

Code under `src/deformer_infer/upstream/` is vendored from upstream and must not
be edited; `tests/test_upstream_verbatim.py` enforces this. See [CLAUDE.md](CLAUDE.md)
for maintainer notes and the verification history.

## License

Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0); see
[LICENSE](LICENSE). The model code is Copyright (c) Meta Platforms, Inc. and
affiliates. Changes made by OpenMIRLab are listed in [NOTICE](NOTICE) and are
released under the same licence. The weights are separately licensed CC BY-NC 4.0
by Meta and are not distributed here. The paper on arXiv carries its own licence
(CC BY-NC-SA 4.0).

## Support

- **Issues:** [github.com/openmirlab/deformer-infer/issues](https://github.com/openmirlab/deformer-infer/issues)
- **Upstream model questions:** [facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer)
