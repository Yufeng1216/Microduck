#!/usr/bin/env bash
# PPO training presets for microduck_rl.
#   bash scripts/train_ppo.sh smoke              # 64 envs x 5 iterations: catches config errors in ~2 min
#   bash scripts/train_ppo.sh velocity           # the walking baseline: 4096 envs x 2000 iterations (~2 h on an RTX 3070 Laptop)
#   bash scripts/train_ppo.sh velocity --resume  # continue the newest velocity run from its last checkpoint
# Any extra arguments are passed straight to `uv run train`.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

PRESET=${1:?usage: train_ppo.sh <smoke|velocity> [--resume] [extra train args]}
shift
RESUME=0
if [ "${1:-}" = "--resume" ]; then RESUME=1; shift; fi

TASK=Mjlab-Velocity-Flat-MicroDuck
case "$PRESET" in
  smoke)    ENVS=64;   ITERS=5;    NAME=smoke ;;
  velocity) ENVS=4096; ITERS=2000; NAME=ppo_velocity_baseline ;;
  *) echo "unknown preset: $PRESET (smoke | velocity)"; exit 1 ;;
esac

cd "$MICRODUCK_WS/microduck_rl"
ARGS=(--env.scene.num-envs "$ENVS" --agent.max-iterations "$ITERS"
      --agent.logger tensorboard --agent.run-name "$NAME")

if [ "$RESUME" = 1 ]; then
  # Newest run directory of this preset, and the highest-numbered checkpoint in it.
  RUN=$(ls -d logs/rsl_rl/velocity/*_"$NAME" 2>/dev/null | sort | tail -1)
  [ -n "$RUN" ] || { echo "no previous $NAME run under logs/rsl_rl/velocity/"; exit 1; }
  CKPT=$(ls "$RUN"/model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
  # rsl_rl counts --agent.max-iterations from the loaded checkpoint, so ask only for what is left.
  LEFT=$((ITERS - CKPT))
  [ "$LEFT" -gt 0 ] || { echo "model_$CKPT.pt already reached $ITERS iterations"; exit 0; }
  echo ">>> resuming $RUN from model_$CKPT.pt: $LEFT iterations left (to $ITERS)"
  ARGS[3]=$LEFT
  ARGS+=(--agent.load-run "$(basename "$RUN")" --agent.load-checkpoint "model_$CKPT.pt" --agent.resume True)
fi

LOG=$MICRODUCK_LOGS/train_${NAME}_$(date +%Y%m%d_%H%M%S).log
echo ">>> uv run train $TASK ${ARGS[*]} $*"
echo ">>> log: $LOG"
uv run train "$TASK" "${ARGS[@]}" "$@" 2>&1 | tee "$LOG"
