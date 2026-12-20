# deformer-infer — maintainer notes

## Scope and status

deformer-infer packages Meta's DeFormer (Or Tal, Yossi Adi; facebookresearch/DeFormer,
arXiv:2612.27220) for inference only: DeFormer-S and DeFormer-M, 12 stems, CUDA and
CPU. Upstream's reference inference needs more than 24 GB and runs out of memory on
an RTX 4090 even for DeFormer-S; this package runs DeFormer-M in about 5 GB with
outputs bit-identical to upstream on the recorded stack. Code and weights are
CC BY-NC 4.0 (non-commercial); the weights download from Hugging Face (public since
2026-12-18, gated before) and are never
bundled. Training, adversarial fine-tuning, evaluation, datasets, MPS and MLX are
permanently out of scope.

Status: 0.1.1, released 2026-12-20, public repository (made public 2026-12-18). Selective stem decoding,
out-of-memory guidance and streaming output (`separate_to_files`, issue 6) are done.

Inference-only boundary: only `deformer/inference.py` and `deformer/model/*.py` are
vendored (upstream's `train/`, `data/`, `losses.py`, `adversarial.py`, `metrics.py`,
`evaluate.py`, `config.py`, `cli.py` and `scripts/` are not). Because the vendored
files stay byte-identical, they keep dormant training-time pieces: activation
checkpointing guarded by `self.training`, the additivity probe
(`additivity_mask`, `forward_summed`), `export_checkpoint` (the tests use it to
write a tiny checkpoint), `compile_attention_blocks` and `count_parameters`. The
package runs models in eval mode and never calls the others. Removing them would
mean patching upstream files; that trade-off was left as is on purpose.

## Layout and ownership

- `src/deformer_infer/upstream/` — vendored upstream inference subset, byte-identical to
  `UPSTREAM_COMMIT` (`tests/test_upstream_verbatim.py`). Never edit; to update, copy
  the new upstream files, update the commit and the digest table, rerun everything.
- `execution.py` — the only owner of memory profiles and precision; reuses upstream
  modules and re-runs `DeFormer.forward` step by step.
- `checkpoints.py` + `config/checkpoints.toml` — the only owner of repo, revision,
  filenames and digests.
- `download.py` — one resolver (`resolve`) used by both `ensure` (loader) and `cache_info` (status).
- `session.py` — `DeFormerSession` lifecycle, `DeFormerResult` and `DeFormerFileResult`;
  `infer()` is upstream `Separator` driving `execution.forward`, `separate_to_files()` runs
  the same windows through `streaming`. Both share `_run` (ready check, stem selection, OOM).
- `streaming.py` — the only owner of streaming overlap-add: one window of accumulator,
  samples handed on once no later window touches them, and `ChunkedResampler`, which
  computes `torchaudio.functional.resample` block by block with torchaudio's own sinc
  kernel (private `_get_sinc_resample_kernel`, default arguments). Bit-identity to
  `Separator.separate` and to `resample` is pinned in `tests/test_streaming.py`; a
  torchaudio change to the kernel or its arguments makes those tests fail.
- `memory.py` — measured per-configuration GPU memory and `DeFormerOutOfMemoryError`; the
  session raises it on CUDA OOM, frees the window first (the stored exception's
  traceback is cleared, or it would keep ~1 GB alive) and stays ready.
- `audio.py` — the single input-normalization and writer boundary (`write_stem` whole,
  `StemFileWriter` block by block with the same float32 conversion and subtypes; for FLAC
  it removes its partial files before raising on a clipping block). `api.py` — one-shot
  `separate()`. `semantics.py` — the result declaration. `cli.py` — `deformer-infer`.
- `tools/generate_golden.py` — records golden digests from upstream code. `tools/memlab/` —
  the research harness behind the profiles (not shipped).

File headers: every module starts with a docstring of a title line, two or three
sentences of rationale, and a `Reads:` line naming its real imports. Upstream files
keep their own headers.

## Rules that the code depends on

- Memory layout changes kernel results. `torch.cat` returns layouts that later kernels
  depend on; the exact profile writes MLP chunks into `torch.empty_like(input)` and
  keeps channels_last when assembling decoder rows. Removing either breaks bit-identity
  (verified by ablation: the golden test fails).
- Row-group counts are measured, not free: attention in 24 (or 6) groups and split 8/32
  were identical; 12 groups (M) and split 16 (S) were not. Keep `ATTN_GROUPS`/`MLP_GROUPS`
  fixed unless the golden test passes on the recording stack.
- Running the up-samplers at batch 1 changes cuDNN results; only `lowest` does that.
- bf16 weight storage applies to modules autocast casts anyway (Linear/Conv); norm and
  affine parameters stay fp32. Parameters are frozen so autocast keeps no cast cache.

Environment hazard: a bare `uv run` in this checkout resolves the newest torch (no lock
file) and once replaced the recorded stack with torch 2.16.0+cu132, leaving CUDA 13
libraries behind; torch 2.9.1 then loaded cuDNN 9.28 and the golden test failed for
every version of the code. Use `.venv/bin/python` (or `uv run --no-sync`), and check
`torch.backends.cudnn.version() == 91002` before trusting a golden result.

## Testing philosophy and commands

Golden digests come from upstream code, not from this package. Float digests are only
valid on the recorded stack (torch 2.9.1+cu128, RTX 4090, sm 8.9) and the golden test
skips elsewhere with the reason. The tiny random checkpoint in `tests/conftest.py`
covers lifecycle, I/O and coordinate tests on CPU without weights.

```bash
uv venv && uv pip install -e ".[dev]"
uv run pytest -q                    # offline suite; sockets to non-loopback hosts fail
uv run pytest -q -m network         # pinned artifacts resolve with the recorded size and SHA-256
uv run pytest -q -m realweights     # golden parity with upstream (needs checkpoints + recorded GPU)
uv run ruff check .
uv run python tools/generate_golden.py   # regenerate golden digests (recording GPU only)
uv run --python 3.12 python <openmirlab-dev>/scripts/readme_style.py --repo .   # README gate
```

Installed-wheel gate (before any release): `python -m build`, install the wheel into a
fresh venv outside the checkout, confirm imports resolve to site-packages, then with
`HF_HUB_OFFLINE=1` run S and M on `tests/golden_input.py` against
`tests/fixtures/golden.json`, repeat `infer`, `release` + `load`, `close`, and the CLI.

## Verification history

- 2026-12-18, RTX 4090, torch 2.9.1+cu128, cuDNN 9.10.2. Unmodified upstream OOMs on a
  single window for S and M. A reference was built by closure proof: each De-Mix block
  and fusion layer rerun alone unbatched vs batched on captured inputs, and for layers
  too large to run whole each Linear, LayerNorm, RMSNorm and SDPA at full batch vs
  chunks; all bit-identical. The exact profile then matched that reference on every
  window of four songs plus silence and a padded tail (226 windows each, S and M), and
  the package's golden test matches upstream digests for S and M.
- Measured per 4-second window (median of three interleaved rounds): M exact bf16
  5.0 GB peak allocated / 3.19 s; M upstream-equivalent 14.8 GB / 3.39 s; M lowest
  4.1 GB; M exact fp32 7.2 GB / 7.60 s; S exact bf16 4.3 GB / 1.15 s.
- bf16 vs fp32 differ by a median 0.75% relative RMS (much more on quiet stems).
- Installed wheel, offline, outside the checkout: golden parity for S and M, repeat
  inference, release/reload and the CLI passed. A real gated download of S into an
  empty cache verified its SHA-256.
- Selective decoding (P7): the decoder is 17% (M) / 37% (S) of window time and almost
  all of it is fusion; fusing only requested slots, with zero rows elsewhere and the
  up-samplers still at batch 12, matched upstream golden digests for the requested
  stems (S and M). One stem: ~14% (M) / ~32% (S) faster per window.
- OOM guidance (P6): with the process capped at 2 GB, DeFormer-M raises the explained
  error, stays ready, has released the window's memory, and separates again after the
  cap is lifted; removing the traceback clearing leaves ~1.08 GB allocated (test fails).
- Streaming output (2026-12-19/20, RTX 4090): `separate_to_files` vs `infer()` + `save()`,
  all 12 stems as decoded float32, bit-identical for a 270 s song: S at 44.1 kHz and at
  48 kHz on the recorded stack (torch 2.9.1+cu128, cuDNN 9.10.2); M at 44.1 kHz and S at
  48 kHz also on torch 2.16.0+cu132; same time either way. The golden test passes on
  main after the streaming merge. Peak host RSS (torch 2.16.0+cu132), S, 12 stems: 5 min 2.02 vs 4.57 GB, 30 min 3.07 vs 18.53 GB, 60 min 4.34 GB vs
  OOM-killed (62 GB host, other jobs running). Offline tests compare against upstream
  `Separator.separate` for short, one-window, on/off-grid, mono, 48/22.05 kHz and subset
  inputs; ablations (emit one sample early, drop the resampler's left context, drop
  both FLAC cleanup paths) each make them fail.
- Not yet verified: bit-identity of the exact profile in fp32 against unbatched fp32
  upstream at full length; other GPUs; the openmirlab-skills entry (none exists yet).
