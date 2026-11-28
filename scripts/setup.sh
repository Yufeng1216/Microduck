#!/usr/bin/env bash
# One-time setup inside WSL: clone the three upstream repos at the pinned
# commits and install both Python environments.
#   bash scripts/setup.sh
# Safe to re-run: existing clones are kept and only checked out to the pin.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: install the NVIDIA driver on Windows (WSL uses it)"; exit 1; }

mkdir -p "$MICRODUCK_WS"
cd "$MICRODUCK_WS"

clone_at() {  # clone_at <dir> <url> <commit>
  local dir=$1 url=$2 commit=$3
  if [ ! -d "$dir/.git" ]; then
    echo ">>> cloning $url"
    git clone "$url" "$dir"
  fi
  git -C "$dir" fetch --quiet origin
  git -C "$dir" checkout --quiet "$commit"
  echo ">>> $dir at $(git -C "$dir" log -1 --format='%h %cs %s')"
}

clone_at microduck_rl   https://github.com/pollen-robotics/microduck_rl     "$PIN_MICRODUCK_RL"
clone_at supermimic     https://github.com/HybridRobotics/supermimic       "$PIN_SUPERMIMIC"
clone_at mjlab_research https://github.com/HybridRobotics/mjlab_research   "$PIN_MJLAB_RESEARCH"

# Two separate environments: microduck_rl needs Python 3.12 / mjlab 1.3.0 (BAM pins it),
# SuperMimic needs Python 3.13 / mjlab 1.6.0 from ../mjlab_research.
echo ">>> uv sync microduck_rl (Python 3.12)"
(cd microduck_rl && uv sync)
echo ">>> uv sync supermimic (Python 3.13)"
(cd supermimic && uv sync)

echo ">>> checking GPU access from both environments"
(cd microduck_rl && uv run python -c "import torch, mjlab; print('microduck_rl:', torch.__version__, 'CUDA', torch.cuda.is_available())")
(cd supermimic   && uv run python -c "import torch, mjlab, supermimic; print('supermimic:  ', torch.__version__, 'CUDA', torch.cuda.is_available())")
echo ">>> done. Next: bash scripts/train_ppo.sh smoke"
