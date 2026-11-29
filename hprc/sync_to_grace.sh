#!/bin/bash
# Run on the Mac. Copies src/ and hprc/ to Grace (asks for your password and Duo once).
#   bash hprc/sync_to_grace.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE=leonn@grace.hprc.tamu.edu
DEST=/scratch/user/leonn/csce477_frames/code
rsync -av --exclude __pycache__ --rsync-path="mkdir -p $DEST && rsync" \
    "$ROOT/src" "$ROOT/hprc" "$REMOTE:$DEST/"
echo "copied to $REMOTE:$DEST/{src,hprc}"
