#!/usr/bin/env bash
# P2b: exact-decoder (no repeat, batched up-samplers) with several lean De-Mix chunkings.
set -u
cd "$(dirname "$0")/../.."
PY="systemd-run --user --scope -q -p MemoryMax=30G $(pwd)/.venv/bin/python"
R=${MEMLAB_RUNS:?set MEMLAB_RUNS to an output directory outside the repository}
until grep -q done "$R/p2fp32.progress" 2>/dev/null; do sleep 20; done
for m in m s; do
  for p in G_lean6 G_lean24 G_split16 G_split8; do
    echo "=== $(date +%T) $m $p" >> "$R/p2b.progress"
    $PY -m tools.memlab.run windows --model $m --profile $p --windows 8 --out "$R/p1/$m/$p" > "$R/p2b-$m-$p.log" 2>&1
    $PY -m tools.memlab.run compare "$R/p1/$m/A_fusion3" "$R/p1/$m/$p" --json "$R/compare/$m-A-vs-$p.json" > /dev/null 2>&1
  done
done
echo "=== $(date +%T) done" >> "$R/p2b.progress"
