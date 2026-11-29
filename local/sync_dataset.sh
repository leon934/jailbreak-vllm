#!/bin/bash
# Run on the Mac. Copies only what Grace needs to run inference and scoring:
#   data/videos/            516 lossless mp4s + manifest.json (about 235 MB)
#   data/dataset.jsonl      every row with its video path and benign/malicious group
#   data/conditions_summary.json
# NOT copied: UCF-101 clips and shards, Alpaca, the StrongREJECT parquet (all already baked
# into the videos and dataset.jsonl), the Mac venv, previews, out/.
# Asks for your password and Duo once.
#   bash local/sync_dataset.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE=leonn@grace.hprc.tamu.edu
DEST=/scratch/user/leonn/csce477_frames/data
rsync -av --partial --rsync-path="mkdir -p $DEST && rsync" \
    "$ROOT/data/videos" "$ROOT/data/dataset.jsonl" "$ROOT/data/conditions_summary.json" \
    "$REMOTE:$DEST/"
echo "copied to $REMOTE:$DEST"
echo "next on Grace: bash /scratch/user/leonn/csce477_frames/code/hprc/check_videos.sh"
