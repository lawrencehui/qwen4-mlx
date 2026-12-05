#!/bin/zsh
# MLX reads its command-buffer batching limits from the environment when the process starts, so they cannot be
# A/B'd inside one process. This runs plain decode (every stage, 512-token prompt) once per setting, the settings
# in turn, for ROUNDS rounds, and logs the median decode tok/s of each run with the load at that moment.
#   ./env_sweep.sh [TAG] [ROUNDS]      writes results/<TAG>.log     (TAG defaults to env_sweep, ROUNDS to 2)
set -u
cd "$(dirname "$0")"
TAG=${1:-env_sweep}
ROUNDS=${2:-2}
M=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp/snapshots/*/ | head -1)
OUT=results/$TAG.log
: > $OUT
settings=(
  "default"
  "MLX_MAX_OPS_PER_BUFFER=5"
  "MLX_MAX_OPS_PER_BUFFER=20"
  "MLX_MAX_OPS_PER_BUFFER=100"
  "MLX_MAX_OPS_PER_BUFFER=300"
  "MLX_MAX_OPS_PER_BUFFER=1000"
  "MLX_METAL_FAST_SYNCH=1"
  "MLX_METAL_FAST_SYNCH=0"
)
for r in $(seq 1 $ROUNDS); do
  for s in "${settings[@]}"; do
    load=$(sysctl -n vm.loadavg | awk '{print $2}')
    if [[ $s == default ]]; then
      line=$(.venv/bin/python -u ab_decode.py "$M" base --reps 6 2>&1 | grep "^base ")
    else
      line=$(env "$s" .venv/bin/python -u ab_decode.py "$M" base --reps 6 2>&1 | grep "^base ")
    fi
    echo "round $r  load $load  $s  ->  $line" >> $OUT
  done
done
echo "done $(date '+%H:%M:%S')" >> $OUT
