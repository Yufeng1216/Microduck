#!/usr/bin/env bash
# Record the motion library with a walking policy (docs/05).
#   bash scripts/record_motions.sh [POLICY] [OUT_DIR]
# POLICY is a .pt checkpoint or an exported .onnx (e.g. Pollen's alpha_walking.onnx).
# Defaults: the newest ppo_velocity_baseline run's last checkpoint, and
# ~/projects/microduck_ws/data/motions/.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$MICRODUCK_WS/microduck_rl"
RUN=$(ls -d logs/rsl_rl/velocity/*_ppo_velocity_baseline 2>/dev/null | sort | tail -1)
LAST=$(ls "$RUN"/model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
CKPT=${1:-$RUN/model_$LAST.pt}
OUT=${2:-$MICRODUCK_WS/data/motions}
echo ">>> policy: $CKPT"
echo ">>> output: $OUT"
uv run python "$MICRODUCK_REPO/scripts/record_motions.py" "$CKPT" "$OUT" 2>&1 \
  | grep -v -E 'iterations limit|To disable|^Module ' | tee "$MICRODUCK_LOGS/record_motions_$(date +%Y%m%d_%H%M%S).log"
