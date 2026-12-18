#!/usr/bin/env bash
# P4 bf16 full-song parity: every window of every input, H_lean24 vs B_attn32_fusion1 (proven equal to upstream; fits beside other GPU jobs). Resumable.
set -u
cd "$(dirname "$0")/../.."
PY="systemd-run --user --scope -q -p MemoryMax=30G $(pwd)/.venv/bin/python"
R=${MEMLAB_RUNS:?set MEMLAB_RUNS to an output directory outside the repository}
F="$R/full"; mkdir -p "$F" "$R/compare"
log() { echo "=== $(date +%T) $*" >> "$R/p4.progress"; }
for m in s m; do
  for p in B_attn32_fusion1 H_lean24; do
    [ -s "$F/$m/$p/meta.json" ] && continue
    log "full $m $p"
    $PY -m tools.memlab.run windows --model $m --profile $p --windows 0 --out "$F/$m/$p" > "$F/$m-$p.log" 2>&1
  done
  log "compare $m"
  $PY -m tools.memlab.run compare "$F/$m/B_attn32_fusion1" "$F/$m/H_lean24" --json "$R/compare/full-$m-B-vs-H.json" > /dev/null 2>&1
done
log done
