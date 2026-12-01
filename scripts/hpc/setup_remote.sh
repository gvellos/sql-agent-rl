#!/usr/bin/env bash
# One-time setup, executed ON THE HPC by `scripts/hpc.sh setup` (streamed over SSH, never copied).
# Installs uv, Python 3.12, vLLM and the model weights into scratch space (BLACKHOLE or /work3),
# so the home quota stays free and GPU jobs start in ~2 min instead of ~10.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-32B-AWQ}"
SCRATCH="${BLACKHOLE:-}"
[ -z "$SCRATCH" ] && SCRATCH="$(ls -d /dtu/blackhole/*/"$(id -u)" 2>/dev/null | head -1 || true)"
[ -z "$SCRATCH" ] && [ -d "/work3/$USER" ] && SCRATCH="/work3/$USER"
if [ -z "$SCRATCH" ]; then
  echo "ERROR: no scratch space found (BLACKHOLE or /work3); not installing into the small home quota." >&2
  exit 1
fi
BASE="$SCRATCH/sql-agent-rl"

mkdir -p "$BASE" "$HOME/.sql-agent-rl/logs"
echo "$BASE" > "$HOME/.sql-agent-rl/base"
echo "Install location: $BASE"
df -h "$BASE" | tail -1

# Everything (uv itself, its Python, its cache, the HF cache) lives under $BASE.
export UV_INSTALL_DIR="$BASE/bin" UV_NO_MODIFY_PATH=1 UV_CACHE_DIR="$BASE/uv-cache"
export UV_PYTHON_INSTALL_DIR="$BASE/python" HF_HOME="$BASE/hf-cache"
export PATH="$BASE/bin:$PATH"

if [ ! -x "$BASE/bin/uv" ]; then
  echo "Installing uv ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

if [ ! -x "$BASE/venv/bin/vllm" ]; then
  echo "Creating venv and installing vLLM (several minutes, ~10 GB) ..."
  uv venv -q --python 3.12 --managed-python "$BASE/venv"
  uv pip install -q --python "$BASE/venv/bin/python" vllm
fi
"$BASE/venv/bin/python" -c "import vllm; print('✓ vLLM', vllm.__version__)"

echo "Downloading $MODEL into $HF_HOME (skips files already there) ..."
"$BASE/venv/bin/python" -c "
from huggingface_hub import snapshot_download
print('✓ model in', snapshot_download('$MODEL'))"
du -sh "$BASE"
