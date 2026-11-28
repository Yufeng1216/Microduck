#!/usr/bin/env bash
# SuperMimic on Microduck, with the local settings measured on the RTX 3070 Laptop
# (8 GB): 2048 envs, policy batch 1024 x 4 batches (notes in docs; the default batch
# of 4096 does not fit).
#   bash scripts/train_supermimic.sh MOTION_FILE [extra train args]
# e.g. bash scripts/train_supermimic.sh ~/projects/microduck_ws/data/microduck_stand_nod.npz --runner.max-iterations 200
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
MOTION=${1:?usage: train_supermimic.sh MOTION_FILE [extra train args]}
shift

export PYTHONPATH="$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE="${WANDB_MODE:-offline}"            # no wandb account needed
export WANDB_DATA_DIR="$MICRODUCK_WS/wandb_data"     # ~/.local is root-owned (see docs/00)

cd "$MICRODUCK_WS/supermimic"
LOG=$MICRODUCK_LOGS/train_supermimic_$(date +%Y%m%d_%H%M%S).log
echo ">>> log: $LOG"
uv run python "$MICRODUCK_REPO/scripts/train_supermimic.py" SuperMimic-GenCoord-Microduck \
  --motion-file "$MOTION" \
  --num-envs 2048 \
  --runner.policy.batch-size 1024 \
  --runner.policy.num-batches 4 \
  "$@" 2>&1 | tee "$LOG"
