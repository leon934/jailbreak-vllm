#!/bin/bash
# Grace login node, no SUs. Downloads the model, Alpaca, StrongREJECT and a per-class UCF-101 sample.
# Extra arguments go to src/download_assets.py, e.g. --per-class 3 or --skip-model.
set -eo pipefail
PROJ=/scratch/user/leonn/csce477_frames
set +u
source "$PROJ/venv/bin/activate"
export CSCE477_PROJ="$PROJ"
exec python "$PROJ/code/src/download_assets.py" "$@"
