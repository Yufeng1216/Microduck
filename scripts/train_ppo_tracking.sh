#!/usr/bin/env bash
# PPO on the Microduck tracking task, mjlab 1.6 (docs/07).
#   bash scripts/train_ppo_tracking.sh smoke            # 64 envs x 5 iterations: catches config errors
#   bash scripts/train_ppo_tracking.sh full ITERATIONS  # 4096 envs, the benchmark run
# Extra arguments go straight to mjlab's train. MOTIONS overrides the motion library.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PRESET=${1:?usage: train_ppo_tracking.sh <smoke|full ITERATIONS> [extra train args]}
shift
case "$PRESET" in
  smoke) ENVS=64;   ITERS=5;  NAME=smoke ;;
  full)  ENVS=4096; ITERS=${1:?full needs an iteration count}; shift; NAME=ppo_tracking ;;
  *) echo "unknown preset: $PRESET (smoke | full)"; exit 1 ;;
esac
MOTIONS=${MOTIONS:-$MICRODUCK_WS/data/motions/*.npz}

export PYTHONPATH="$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party${PYTHONPATH:+:$PYTHONPATH}"
cd "$MICRODUCK_WS/supermimic"
LOG=$MICRODUCK_LOGS/train_${NAME}_$(date +%Y%m%d_%H%M%S).log
echo ">>> log: $LOG"
uv run python "$MICRODUCK_REPO/scripts/train_ppo_tracking.py" Mjlab-Tracking-Flat-Microduck \
  --env.scene.num-envs "$ENVS" \
  --env.commands.motion.motion-file "$MOTIONS" \
  --agent.max-iterations "$ITERS" \
  --agent.logger tensorboard \
  --agent.run-name "$NAME" \
  "$@" 2>&1 | tee "$LOG"
