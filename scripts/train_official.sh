#!/usr/bin/env bash
# The benchmark with each method's official training length (docs/07):
#   PPO        : mjlab's tracking config, 30,000 iterations (resumes the newest
#                *_ppo_tracking run if there is one, ~13 h from scratch on an RTX 3070 Laptop)
#   SuperMimic : official config (1,000,000 sim steps, i.e. no real end), stopped when
#                its tracking error stops improving, at most 13 h (scripts/stop_on_plateau.py)
# They run one after the other: both need most of the 8 GB GPU.
#   bash scripts/train_official.sh [ppo|supermimic|both]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
WHICH=${1:-both}
PPO_TOTAL=${PPO_TOTAL:-30000}
SM_MAX_H=${SM_MAX_H:-13}
MOTIONS=${MOTIONS:-$MICRODUCK_WS/data/motions/*.npz}
export MOTIONS
stamp() { date '+%Y-%m-%d %H:%M:%S'; }

if [ "$WHICH" = ppo ] || [ "$WHICH" = both ]; then
  RUNS=$MICRODUCK_WS/supermimic/logs/rsl_rl/microduck_tracking
  RUN=$(ls -d "$RUNS"/*_ppo_tracking 2>/dev/null | sort | tail -1 || true)
  if [ -n "$RUN" ] && ls "$RUN"/model_*.pt >/dev/null 2>&1; then
    CKPT=$(ls "$RUN"/model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
    LEFT=$((PPO_TOTAL - CKPT))   # rsl_rl counts --agent.max-iterations from the checkpoint
    if [ "$LEFT" -gt 0 ]; then
      echo "=== $(stamp) PPO resume $(basename "$RUN") from model_$CKPT.pt: $LEFT iterations left (to $PPO_TOTAL)"
      bash "$MICRODUCK_REPO/scripts/train_ppo_tracking.sh" full "$LEFT" \
        --agent.resume True --agent.load-run "$(basename "$RUN")" --agent.load-checkpoint "model_$CKPT.pt"
    else
      echo "=== PPO already at model_$CKPT.pt (>= $PPO_TOTAL)"
    fi
  else
    echo "=== $(stamp) PPO start: $PPO_TOTAL iterations"
    bash "$MICRODUCK_REPO/scripts/train_ppo_tracking.sh" full "$PPO_TOTAL"
  fi
  echo "=== $(stamp) PPO done"
fi

if [ "$WHICH" = supermimic ] || [ "$WHICH" = both ]; then
  echo "=== $(stamp) SuperMimic start: until the tracking error plateaus, at most $SM_MAX_H h"
  python3 "$MICRODUCK_REPO/scripts/stop_on_plateau.py" --metric Metrics/motion/error_body_pos --max-h "$SM_MAX_H" -- \
    bash "$MICRODUCK_REPO/scripts/train_supermimic.sh" "$MOTIONS" --runner.max-iterations 1000000
  echo "=== $(stamp) SuperMimic done"
fi
