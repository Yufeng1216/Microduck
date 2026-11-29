#!/usr/bin/env bash
# Run the BAM port check: the same pendulum rollouts with the original BAM (mjlab 1.3,
# microduck_rl env) and with third_party/bam (mjlab 1.6, mjlab_research env), then compare.
#   bash scripts/bam_port/run_check.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
HERE=$MICRODUCK_REPO/scripts/bam_port
OUT=$MICRODUCK_LOGS/bam_port
mkdir -p "$OUT"

echo ">>> mjlab 1.3 + original BAM"
(cd "$MICRODUCK_WS/microduck_rl" && uv run python "$HERE/rollout_pendulum.py" "$OUT/out_13.npz")

echo ">>> mjlab 1.6 + ported BAM"
PYTHONPATH="$MICRODUCK_REPO/third_party" "$PY16" "$HERE/rollout_pendulum.py" "$OUT/out_16.npz"

echo ">>> compare"
"$PY16" "$HERE/compare.py" "$OUT/out_13.npz" "$OUT/out_16.npz"
