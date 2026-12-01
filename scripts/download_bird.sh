#!/usr/bin/env bash
# Download a BIRD split into data/bird/<split>/ (or $BIRD_DIR/<split>: `scripts/hpc.sh data` uses
# this to put BIRD on HPC scratch). Source: https://bird-bench.github.io  (licence: CC BY-SA 4.0)
#   dev   (default): 1,534 questions over 11 databases, ~1.4 GB   -> evaluation
#   train (SPLIT=train): 9,428 questions over 69 databases, ~30 GB -> RL training
set -euo pipefail

SPLIT="${SPLIT:-dev}"
DEST="${BIRD_DIR:-$(cd "$(dirname "$0")/.." && pwd)/data/bird}"
URL="https://bird-bench.oss-cn-beijing.aliyuncs.com/$SPLIT.zip"

if [ -f "$DEST/$SPLIT/$SPLIT.json" ] && [ -d "$DEST/$SPLIT/${SPLIT}_databases" ]; then
  echo "BIRD $SPLIT already present at $DEST/$SPLIT"; exit 0
fi

mkdir -p "$DEST"
echo "Downloading $URL ..."
curl -L --fail -sS -o "$DEST/$SPLIT.zip" "$URL"
echo "Unzipping ..."
unzip -q -o "$DEST/$SPLIT.zip" -d "$DEST"
rm "$DEST/$SPLIT.zip"

# The archive has gone by several names over time; normalise to <dest>/<split>/
[ -d "$DEST/$SPLIT" ] || mv "$DEST/${SPLIT}"_* "$DEST/$SPLIT" 2>/dev/null || true
if [ -f "$DEST/$SPLIT/${SPLIT}_databases.zip" ]; then
  unzip -q -o "$DEST/$SPLIT/${SPLIT}_databases.zip" -d "$DEST/$SPLIT"
  rm "$DEST/$SPLIT/${SPLIT}_databases.zip"
fi
rm -rf "$DEST/__MACOSX" "$DEST/$SPLIT/__MACOSX"
echo "BIRD $SPLIT ready at $DEST/$SPLIT"; du -sh "$DEST/$SPLIT"
