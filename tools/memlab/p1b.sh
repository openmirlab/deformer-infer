#!/usr/bin/env bash
# Follow-up: op-level proof for M fusion0 (too large to run whole), after p1.sh finishes.
set -u
cd "$(dirname "$0")/../.."
PY="systemd-run --user --scope -q -p MemoryMax=30G $(pwd)/.venv/bin/python"
R=${MEMLAB_RUNS:?set MEMLAB_RUNS to an output directory outside the repository}
until grep -q "done" "$R/p1.progress" 2>/dev/null; do sleep 20; done
for p in A_fusion3 B_attn32_fusion1; do
  echo "=== $(date +%T) ops m fusion0 $p" >> "$R/p1.progress"
  $PY -m tools.memlab.layercheck --ops --model m --run-profile B_attn32_fusion1 --check-profile $p \
    --layer fusion0 --json "$R/layercheck/m-$p-fusion0-ops.json" > "$R/layercheck/m-$p-fusion0-ops.log" 2>&1
done
echo "=== $(date +%T) p1b done" >> "$R/p1.progress"
