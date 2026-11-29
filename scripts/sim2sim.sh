#!/usr/bin/env bash
# Sim2sim (docs/07 §5): GPU recording -> check the CPU rebuild -> CPU closed loop.
#   bash scripts/sim2sim.sh [gpu|check|run|all]      (default: all)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
RUN=$(ls -d "$MICRODUCK_RUNS"/rsl_rl/microduck_tracking/*_ppo_tracking | sort | tail -1)
CKPT=$RUN/model_29999.pt
ONNX=$(ls "$RUN"/*.onnx | head -1)
GPU=$MICRODUCK_WS/data/sim2sim/gpu_nominal.npz
STEP=${1:-all}

if [[ $STEP == gpu || $STEP == all ]]; then
  PYTHONPATH="$MICRODUCK_REPO/src:$MICRODUCK_REPO/third_party:$MICRODUCK_REPO/scripts" \
    "$PY16" "$MICRODUCK_REPO/scripts/sim2sim_gpu.py" "$CKPT" "$GPU" 2>&1 | grep -E '^GPU|^wrote|Error|Traceback|^  File'
fi
# CPU side: the microduck_rl environment (MuJoCo 3.10 on the CPU, the original BAM package)
cd "$MICRODUCK_WS/microduck_rl"
if [[ $STEP == check || $STEP == all ]]; then
  uv run python "$MICRODUCK_REPO/scripts/sim2sim.py" check "$ONNX" "$GPU"
fi
if [[ $STEP == run || $STEP == all ]]; then
  uv run python "$MICRODUCK_REPO/scripts/sim2sim.py" run "$ONNX" "$GPU" "$MICRODUCK_REPO/results/sim2sim.json"
fi
