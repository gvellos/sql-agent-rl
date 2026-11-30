#!/usr/bin/env bash
# One-time setup, executed ON THE HPC by `scripts/hpc.sh setup` (streamed over SSH, never copied).
# Installs uv + a Python 3.12 venv with vLLM into scratch space, so the home quota stays free.
set -euo pipefail

SCRATCH="${BLACKHOLE:-}"
[ -z "$SCRATCH" ] && [ -d "/work3/$USER" ] && SCRATCH="/work3/$USER"
SCRATCH="${SCRATCH:-$HOME}"
BASE="$SCRATCH/sql-agent-rl"

mkdir -p "$BASE" "$HOME/.sql-agent-rl/logs"
echo "$BASE" > "$HOME/.sql-agent-rl/base"
echo "Install location: $BASE"
df -h "$BASE" | tail -1

if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  echo "Installing uv (Python package manager) into ~/.local/bin ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$BASE/uv-cache"

if [ ! -x "$BASE/venv/bin/vllm" ]; then
  echo "Creating venv and installing vLLM (several minutes, ~10 GB) ..."
  uv venv --python 3.12 "$BASE/venv"
  uv pip install --python "$BASE/venv/bin/python" vllm
fi

"$BASE/venv/bin/python" -c "import vllm; print('✓ vLLM', vllm.__version__, 'installed in', '$BASE/venv')"
