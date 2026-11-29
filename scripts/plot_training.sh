#!/usr/bin/env bash
# Training curves -> assets/training_curves.png (docs/06).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
"$PY16" "$MICRODUCK_REPO/scripts/plot_training.py" "$MICRODUCK_RUNS/rsl_rl/microduck_tracking" "${1:-$MICRODUCK_REPO/assets/training_curves.png}"
