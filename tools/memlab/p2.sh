#!/usr/bin/env bash
# P2: parity of each candidate profile against A_fusion3 on the 32-window set, S and M.
set -u
cd "$(dirname "$0")/../.."
PY="systemd-run --user --scope -q -p MemoryMax=30G $(pwd)/.venv/bin/python"
R=${MEMLAB_RUNS:?set MEMLAB_RUNS to an output directory outside the repository}
for m in m s; do
  for p in C_frozen C_wbf16 D_perslot_frozen F_lean12 F_lean24_wbf16; do
    echo "=== $(date +%T) $m $p" >> "$R/p2.progress"
    $PY -m tools.memlab.run windows --model $m --profile $p --windows 8 --out "$R/p1/$m/$p" > "$R/p2-$m-$p.log" 2>&1
    $PY -m tools.memlab.run compare "$R/p1/$m/A_fusion3" "$R/p1/$m/$p" --json "$R/compare/$m-A-vs-$p.json" > /dev/null 2>&1
  done
done
echo "=== $(date +%T) done" >> "$R/p2.progress"
