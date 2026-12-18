#!/usr/bin/env bash
# P3 idle-GPU benchmarks (interleaved rounds) then P4 full-song parity (every window of every input).
set -u
cd "$(dirname "$0")/../.."
PY="systemd-run --user --scope -q -p MemoryMax=30G $(pwd)/.venv/bin/python"
R=${MEMLAB_RUNS:?set MEMLAB_RUNS to an output directory outside the repository}
B="$R/bench"; F="$R/full"; mkdir -p "$B" "$F" "$R/compare"
log() { echo "=== $(date +%T) $*" >> "$R/p3p4.progress"; }
done_() { [ -s "$1" ] && { echo "=== $(date +%T) skip $1" >> "$R/p3p4.progress"; return 0; }; return 1; }  # resume support
for round in 1 2 3; do
  for m in s m; do
    for p in A_fusion3 B_attn32_fusion1 C_wbf16 H_lean24 F_lean24_wbf16; do
      done_ "$B/r$round-$m-$p.json" || { log "bench r$round $m $p"; $PY -m tools.memlab.run bench --model $m --profile $p --repeats 5 --json "$B/r$round-$m-$p.json" > /dev/null 2>&1; }
    done
    for p in H_lean24_fp B_attn32_fusion1; do
      done_ "$B/fp32-r$round-$m-$p.json" || { log "bench fp32 r$round $m $p"; $PY -m tools.memlab.run bench --model $m --profile $p --precision fp32 --repeats 3 --json "$B/fp32-r$round-$m-$p.json" > /dev/null 2>&1; }
    done
  done
done
for m in s m; do
  for p in A_fusion3 H_lean24 F_lean24_wbf16; do
    done_ "$B/song-$m-$p.json" || { log "song $m $p"; $PY -m tools.memlab.run bench --model $m --profile $p --repeats 1 --song --json "$B/song-$m-$p.json" > /dev/null 2>&1; }
  done
  done_ "$B/song-fp32-$m-H_lean24_fp.json" || { log "song fp32 $m H_lean24_fp"; $PY -m tools.memlab.run bench --model $m --profile H_lean24_fp --precision fp32 --repeats 1 --song --json "$B/song-fp32-$m-H_lean24_fp.json" > /dev/null 2>&1; }
done
for m in s m; do
  for p in A_fusion3 H_lean24; do
    done_ "$F/$m/$p/meta.json" || { log "full $m $p"; $PY -m tools.memlab.run windows --model $m --profile $p --windows 0 --out "$F/$m/$p" > "$F/$m-$p.log" 2>&1; }
  done
  $PY -m tools.memlab.run compare "$F/$m/A_fusion3" "$F/$m/H_lean24" --json "$R/compare/full-$m-A-vs-H.json" > /dev/null 2>&1
  for p in B_attn32_fusion1 H_lean24_fp; do
    done_ "$F/fp32-$m/$p/meta.json" || { log "full fp32 $m $p"; $PY -m tools.memlab.run windows --model $m --profile $p --precision fp32 --windows 8 --out "$F/fp32-$m/$p" > "$F/fp32-$m-$p.log" 2>&1; }
  done
  $PY -m tools.memlab.run compare "$F/fp32-$m/B_attn32_fusion1" "$F/fp32-$m/H_lean24_fp" --json "$R/compare/full-fp32-$m-B-vs-H.json" > /dev/null 2>&1
  $PY -m tools.memlab.run compare "$F/fp32-$m/B_attn32_fusion1" "$F/$m/A_fusion3" --json "$R/compare/full-$m-fp32-vs-bf16.json" > /dev/null 2>&1
done
log done
