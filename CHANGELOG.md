# Changelog

## 0.1.0 (unreleased)

First version.

- DeFormer-S and DeFormer-M inference with the upstream model code vendored byte for byte.
- `exact` memory profile (default): about 5 GB for DeFormer-M on an RTX 4090, bit-identical to upstream on the recorded stack; opt-in `lowest` (about 4.1 GB, outputs differ by a median 0.11%) and `reference` profiles.
- `bf16` (upstream behaviour) and `fp32` precision.
- Checkpoint download from `facebook/DeFormer` at a pinned revision with SHA-256 verification, manual placement and a configurable cache root.
- `DeFormerSession` lifecycle, one-shot `separate()`, `deformer-infer` CLI, WAV float32 / FLAC 16 / FLAC 24 output with clipping protection.
- `semantics()` result declaration.
- Selective decoding: `infer(stems=[...])` decodes only the requested stems, bit-identical to a full run.
- `DeFormerOutOfMemoryError`: GPU out-of-memory raises an explained error with options ordered by accuracy cost; no automatic downgrade; the session stays usable.
- README credits SCNet for the band-split layers and uses the authors' preferred DeFormer citation.
- `DeFormerSession.separate_to_files()` streams stems to disk: each part is written once no later window can change it, so host RAM no longer grows with input length. The files equal `infer()` + `save()` bit for bit, including resampled input (the resampling back to the input rate is computed block by block with torchaudio's own kernel). For FLAC, a clipping part removes the partial files and raises. The CLI now uses it. Peak host RAM for 12 stems from a 30-minute input: 3.1 GB instead of 18.5 GB (DeFormer-S, RTX 4090).
