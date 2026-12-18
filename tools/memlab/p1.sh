#!/usr/bin/env bash
# P0 closure proofs then P1 reproduction of the A/B/C profiles. Detached-safe; logs per step.
set -u
cd "$(dirname "$0")/../.."
PY="systemd-run --user --scope -q -p MemoryMax=30G $(pwd)/.venv/bin/python"
R=${MEMLAB_RUNS:?set MEMLAB_RUNS to an output directory outside the repository}
mkdir -p "$R/layercheck" "$R/compare"
step() { echo "=== $(date +%T) $*" >> "$R/p1.progress"; }
for m in s m; do
  for p in A_fusion3 B_attn32_fusion1; do
    step "ops $m fusion1 $p"
    $PY -m tools.memlab.layercheck --ops --model $m --run-profile B_attn32_fusion1 --check-profile $p \
      --layer fusion1 --json "$R/layercheck/$m-$p-fusion1-ops.json" > "$R/layercheck/$m-$p-fusion1-ops.log" 2>&1
  done
  for p in A_fusion3 B_attn32_fusion1 C_attn6_mlp6_fusion1; do
    step "layers $m $p"
    $PY -m tools.memlab.layercheck --model $m --run-profile B_attn32_fusion1 --check-profile $p \
      --json "$R/layercheck/$m-$p-layers.json" > "$R/layercheck/$m-$p-layers.log" 2>&1
  done
done
for m in s m; do
  for p in A_fusion3 B_attn32_fusion1 C_attn6_mlp6_fusion1; do
    step "windows $m $p"
    mkdir -p "$R/p1"
    $PY -m tools.memlab.run windows --model $m --profile $p --windows 8 --out "$R/p1/$m/$p" > "$R/p1-$m-$p.log" 2>&1
  done
  step "windows $m B repeat"
  $PY -m tools.memlab.run windows --model $m --profile B_attn32_fusion1 --windows 8 --out "$R/p1/$m/B_repeat" > "$R/p1-$m-B_repeat.log" 2>&1
  for p in B_attn32_fusion1 C_attn6_mlp6_fusion1 B_repeat; do
    step "compare $m A vs $p"
    $PY -m tools.memlab.run compare "$R/p1/$m/A_fusion3" "$R/p1/$m/$p" --json "$R/compare/$m-A-vs-$p.json" > "$R/compare/$m-A-vs-$p.log" 2>&1
  done
done
step "done"
