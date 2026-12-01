#!/usr/bin/env bash
# Download the BIRD dev set (1,534 questions over 11 databases) into data/bird/dev/
# (or into $BIRD_DIR/dev: `scripts/hpc.sh data` uses this to put BIRD on HPC scratch).
# Source: https://bird-bench.github.io  (licence: CC BY-SA 4.0)
set -euo pipefail

DEST="${BIRD_DIR:-$(cd "$(dirname "$0")/.." && pwd)/data/bird}"
URL="https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"

if [ -f "$DEST/dev/dev.json" ] && [ -d "$DEST/dev/dev_databases" ]; then
  echo "BIRD dev already present at $DEST/dev"; exit 0
fi

mkdir -p "$DEST"
curl -L --fail -o "$DEST/dev.zip" "$URL"
unzip -q -o "$DEST/dev.zip" -d "$DEST"
rm "$DEST/dev.zip"

# The archive has gone by several names over time; normalise to data/bird/dev/
[ -d "$DEST/dev" ] || mv "$DEST"/dev_* "$DEST/dev" 2>/dev/null || true
if [ -f "$DEST/dev/dev_databases.zip" ]; then
  unzip -q -o "$DEST/dev/dev_databases.zip" -d "$DEST/dev"
  rm "$DEST/dev/dev_databases.zip"
fi
rm -rf "$DEST/__MACOSX" "$DEST/dev/__MACOSX"
echo "BIRD dev ready at $DEST/dev"
