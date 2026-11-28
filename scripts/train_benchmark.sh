#!/usr/bin/env bash
# The benchmark: PPO, then SuperMimic, on the Microduck tracking task with the motion
# library, each with the same ~3 h wall-clock budget on an RTX 3070 Laptop (docs/07).
# They run one after the other: both need most of the 8 GB GPU.
#   bash scripts/train_benchmark.sh [ppo|supermimic|both]
# Budgets were set from measured speeds: PPO 1.64 s/iteration at 4096 envs,
# SuperMimic ~3.8 s per 10 sim steps at 2048 envs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
WHICH=${1:-both}
PPO_ITERS=${PPO_ITERS:-6500}          # x 1.64 s ~ 3.0 h
SM_STEPS=${SM_STEPS:-28000}           # x 0.38 s ~ 3.0 h
MOTIONS=${MOTIONS:-$MICRODUCK_WS/data/motions/*.npz}
export MOTIONS

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
if [ "$WHICH" = ppo ] || [ "$WHICH" = both ]; then
  echo "=== $(stamp) PPO start: $PPO_ITERS iterations"
  bash "$MICRODUCK_REPO/scripts/train_ppo_tracking.sh" full "$PPO_ITERS"
  echo "=== $(stamp) PPO done"
fi
if [ "$WHICH" = supermimic ] || [ "$WHICH" = both ]; then
  echo "=== $(stamp) SuperMimic start: $SM_STEPS sim steps"
  bash "$MICRODUCK_REPO/scripts/train_supermimic.sh" "$MOTIONS" --runner.max-iterations "$SM_STEPS"
  echo "=== $(stamp) SuperMimic done"
fi
