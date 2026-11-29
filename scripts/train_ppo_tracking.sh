#!/usr/bin/env bash
# PPO on the Microduck tracking task, mjlab 1.6 (docs/06).
#   bash scripts/train_ppo_tracking.sh smoke                 # 64 envs x 5 iterations: catches config errors
#   bash scripts/train_ppo_tracking.sh full [ITERATIONS]     # 4096 envs, default 30,000 (mjlab's official count)
#   bash scripts/train_ppo_tracking.sh full [ITERS] --resume # continue the newest run of NAME from its last checkpoint
# Extra arguments go straight to mjlab's train. MOTIONS overrides the motion library,
# NAME the run name (default ppo_tracking). Runs are written to $MICRODUCK_RUNS.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PRESET=${1:?usage: train_ppo_tracking.sh <smoke|full [ITERATIONS] [--resume]> [extra train args]}
shift
case "$PRESET" in
  smoke) ENVS=64; ITERS=5; NAME=smoke ;;
  full)
    ENVS=4096; ITERS=30000
    if [[ "${1:-}" =~ ^[0-9]+$ ]]; then ITERS=$1; shift; fi
    NAME=${NAME:-ppo_tracking} ;;
  *) echo "unknown preset: $PRESET (smoke | full)"; exit 1 ;;
esac
RESUME=()
if [ "${1:-}" = "--resume" ]; then
  shift
  RUN=$(ls -d "$MICRODUCK_RUNS"/rsl_rl/microduck_tracking/*_"$NAME" 2>/dev/null | sort | tail -1 || true)
  [ -n "$RUN" ] || { echo "no previous $NAME run in $MICRODUCK_RUNS/rsl_rl/microduck_tracking"; exit 1; }
  CKPT=$(ls "$RUN"/model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
  LEFT=$((ITERS - CKPT))   # rsl_rl counts --agent.max-iterations from the loaded checkpoint
  [ "$LEFT" -gt 0 ] || { echo "model_$CKPT.pt already reached $ITERS iterations"; exit 0; }
  echo ">>> resuming $(basename "$RUN") from model_$CKPT.pt: $LEFT iterations left (to $ITERS)"
  ITERS=$LEFT
  RESUME=(--agent.resume True --agent.load-run "$(basename "$RUN")" --agent.load-checkpoint "model_$CKPT.pt")
fi
MOTIONS=${MOTIONS:-$MICRODUCK_WS/data/motions/*.npz}

export PYTHONPATH="$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$MICRODUCK_RUNS"
cd "$MICRODUCK_RUNS"   # mjlab writes logs/rsl_rl/... relative to here; --log-root makes it explicit
LOG=$MICRODUCK_LOGS/train_${NAME}_$(date +%Y%m%d_%H%M%S).log
echo ">>> log: $LOG"
"$PY16" "$MICRODUCK_REPO/scripts/train_ppo_tracking.py" Mjlab-Tracking-Flat-Microduck \
  --log-root "$MICRODUCK_RUNS/rsl_rl" \
  --env.scene.num-envs "$ENVS" \
  --env.commands.motion.motion-file "$MOTIONS" \
  --agent.max-iterations "$ITERS" \
  --agent.logger tensorboard \
  --agent.run-name "$NAME" \
  "${RESUME[@]}" "$@" 2>&1 | tee "$LOG"
