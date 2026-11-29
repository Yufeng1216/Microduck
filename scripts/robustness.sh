#!/usr/bin/env bash
# Robustness check (docs/07 §4) -> results/robustness.json.
#   bash scripts/robustness.sh [CHECKPOINT]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export PYTHONPATH="$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party:$MICRODUCK_REPO/scripts${PYTHONPATH:+:$PYTHONPATH}"
RUN=$(ls -d "$MICRODUCK_RUNS"/rsl_rl/microduck_tracking/*_ppo_tracking | sort | tail -1)
"$PY16" "$MICRODUCK_REPO/scripts/robustness.py" "${1:-$RUN/model_29999.pt}" "$MICRODUCK_REPO/results/robustness.json" 2>&1 | grep -E '^>>>|^wrote|Error|Traceback|^  File'
