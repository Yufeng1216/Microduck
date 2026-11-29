#!/usr/bin/env bash
# Evaluate a trained tracking policy clip by clip (docs/07).
#   bash scripts/evaluate.sh [CHECKPOINT] [OUT.json]
# Default: the newest ppo_tracking run's last checkpoint -> results/ppo.json.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export PYTHONPATH="$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party${PYTHONPATH:+:$PYTHONPATH}"
RUNS=$MICRODUCK_RUNS/rsl_rl/microduck_tracking
if [ -n "${1:-}" ]; then
  CKPT=$1
else
  RUN=$(ls -d "$RUNS"/*_ppo_tracking | sort | tail -1)
  CKPT=$RUN/model_$(ls "$RUN"/model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1/' | sort -n | tail -1).pt
fi
OUT=${2:-$MICRODUCK_REPO/results/ppo.json}
mkdir -p "$(dirname "$OUT")"
echo ">>> $CKPT"
"$PY16" "$MICRODUCK_REPO/scripts/evaluate.py" "$CKPT" "$OUT" 2>&1 | grep -v -E 'iterations limit|To disable|^Module '
