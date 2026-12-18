# memlab: how the memory profiles were found and verified

Research harness (not shipped in the wheel) that produced the evidence behind
`src/deformer_infer/execution.py`. It imports a separate, unmodified
facebookresearch/DeFormer checkout and applies execution profiles as
instance-level overrides, so every measurement runs the original code.

- `variants.py` - candidate profiles (A/B/C/... and the lean/no-repeat paths).
- `layercheck.py` - layer-level and op-level closure proofs against the unbatched upstream layers.
- `run.py` - `windows` (save per-window stems), `compare` (metrics), `bench` (memory/time).
- `probe_stages.py`, `probe_layout.py` - where the peak sits; the memory-layout probe.
- `*.sh` - the drivers used for P1-P4.

Environment: `DEFORMER_UPSTREAM` (upstream checkout), `MEMLAB_SONGS`
(`name=path,...`, private audio stays outside the repo), `MEMLAB_RUNS` (output
directory), optional `DEFORMER_INFER_CACHE_DIR`. Results and conclusions are
summarized in CLAUDE.md ("Verification history").
