#!/usr/bin/env bash
# Download the DeepPCB dataset (1,500 PCB image pairs, 6 defect classes).
# Source: https://github.com/tangsanli5201/DeepPCB
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/raw/DeepPCB"

if [ -d "$DEST/PCBData" ]; then
  echo "DeepPCB already present at $DEST"
  exit 0
fi

git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git "$DEST"
rm -rf "$DEST/.git"
echo "Downloaded DeepPCB to $DEST"
