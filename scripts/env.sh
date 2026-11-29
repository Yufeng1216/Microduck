#!/usr/bin/env bash
# Shared settings for every script in scripts/. Source it, don't run it:
#   source scripts/env.sh
#
# The upstream repos (microduck_rl, mjlab_research) live in a
# workspace inside WSL's own filesystem, not on the Windows drive: training
# reads and writes thousands of files, and /mnt/d is several times slower.

# Where the upstream repos are cloned (override before sourcing if you want another place).
export MICRODUCK_WS="${MICRODUCK_WS:-$HOME/projects/microduck_ws}"

# This repo (the folder that holds scripts/).
export MICRODUCK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# uv installs itself to ~/.local/bin, which non-login shells (wsl -- bash script.sh) don't have on PATH.
export PATH="$HOME/.local/bin:$PATH"

# uv keeps the Python interpreters it downloads here. The default
# (~/.local/share/uv/python) fails if ~/.local was created by root.
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$MICRODUCK_WS/.uv-python}"

# First `uv sync` downloads ~2 GB of CUDA wheels; uv's default 30 s timeout can abort it.
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"

# Upstream commits this project is tested against (see docs/00_environment.md).
export PIN_MICRODUCK_RL="0daab160d3fb1c2cbaba16a4a19052f36709dd9e"   # 2026-11-10, branch develop
export PIN_MJLAB_RESEARCH="379c55e88b1dec73f93943e524a879b2ebbf45c5" # 2026-11-20, branch main

# The mjlab 1.6 environment (tracking task, ported BAM). Called directly, not via
# `uv run`, which would re-sync it without the cu130 extra and swap the torch build.
export PY16="$MICRODUCK_WS/mjlab_research/.venv/bin/python"

# Training runs of the tracking task (rsl_rl writes <experiment>/<time>_<name>/ in here).
export MICRODUCK_RUNS="$MICRODUCK_WS/runs"

# Logs written by our scripts (speed tests, training stdout).
export MICRODUCK_LOGS="$MICRODUCK_WS/logs"
mkdir -p "$MICRODUCK_LOGS"
