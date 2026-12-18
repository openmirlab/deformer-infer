#!/usr/bin/env bash
# Full-precision (fp32 body, TF32 off) runs: memory/time per profile, determinism, and the bf16-vs-fp32 noise floor.
set -u
cd "$(dirname "$0")/../.."
PY="systemd-run --user --scope -q -p MemoryMax=30G $(pwd)/.venv/bin/python"
R=${MEMLAB_RUNS:?set MEMLAB_RUNS to an output directory outside the repository}
until grep -q done "$R/p2.progress" 2>/dev/null; do sleep 20; done
for m in m s; do
  for p in F_lean12 B_attn32_fusion1; do
    echo "=== $(date +%T) fp32 $m $p" >> "$R/p2fp32.progress"
    $PY -m tools.memlab.run windows --model $m --profile $p --precision fp32 --windows 8 --out "$R/fp32/$m/$p" > "$R/fp32-$m-$p.log" 2>&1
  done
  $PY -m tools.memlab.run compare "$R/fp32/$m/F_lean12" "$R/fp32/$m/B_attn32_fusion1" --json "$R/compare/$m-fp32-lean-vs-B.json" > /dev/null 2>&1
  $PY -m tools.memlab.run compare "$R/fp32/$m/F_lean12" "$R/p1/$m/A_fusion3" --json "$R/compare/$m-fp32-vs-bf16.json" > /dev/null 2>&1
done
echo "=== $(date +%T) done" >> "$R/p2fp32.progress"
