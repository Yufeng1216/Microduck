#!/usr/bin/env bash
# PPO rollout GIFs for the README: assets/ppo_<clip>.gif (docs/07).
#   bash scripts/render_policy.sh [CHECKPOINT]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export PYTHONPATH="$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party:$MICRODUCK_REPO/scripts${PYTHONPATH:+:$PYTHONPATH}"
RUNS=$MICRODUCK_RUNS/rsl_rl/microduck_tracking
RUN=$(ls -d "$RUNS"/*_ppo_tracking | sort | tail -1)
CKPT=${1:-$RUN/model_29999.pt}
OUT=$MICRODUCK_WS/data/rollouts
CLIPS="walk_fwd_0 walk_left_0 walk_turn_left_0 walk_fwd_turn_left_0"
"$PY16" "$MICRODUCK_REPO/scripts/render_policy.py" "$CKPT" "$OUT" $CLIPS 2>&1 | grep -v -E 'iterations limit|To disable|^Module '
for c in $CLIPS; do
  name=${c#walk_}; name=${name%_0}
  MUJOCO_GL=egl "$PY16" "$MICRODUCK_REPO/scripts/render_motion.py" gif "$MICRODUCK_REPO/assets/ppo_$name.gif" "$OUT/$c.npz"
done
