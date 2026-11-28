#!/usr/bin/env bash
# Speed and memory test: a short PPO run of the Microduck walking task.
#   bash scripts/bench.sh [NUM_ENVS=4096] [ITERATIONS=40]
# Prints seconds per iteration and peak GPU memory (sampled every 3 s).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

N=${1:-4096}
IT=${2:-40}
LOG=$MICRODUCK_LOGS/bench_${N}.log
GPU=$MICRODUCK_LOGS/bench_${N}_gpu.csv
rm -f "$GPU"

( while true; do
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits >> "$GPU"
    sleep 3
  done ) &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

cd "$MICRODUCK_WS/microduck_rl"
uv run train Mjlab-Velocity-Flat-MicroDuck \
  --env.scene.num-envs "$N" --agent.max-iterations "$IT" \
  --agent.logger tensorboard --agent.run-name "bench$N" > "$LOG" 2>&1
STATUS=$?

echo "exit code: $STATUS   (full log: $LOG)"
grep -E "Collection time|Iteration time|Time elapsed" "$LOG" | tail -3
echo "peak GPU memory [MiB], utilization [%] (whole GPU, includes the Windows desktop):"
sort -t, -k1 -n "$GPU" | tail -1
