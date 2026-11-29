#!/bin/bash
# Grace login node (light: decodes 516 small videos, a minute or so). Usage:
#   bash check_videos.sh               # all videos
#   bash check_videos.sh --sample 50   # quick spot check
set -eo pipefail
PROJ=/scratch/user/leonn/csce477_frames
set +u
source "$PROJ/venv/bin/activate"
exec python "$PROJ/code/src/check_videos.py" --proj "$PROJ" "$@"
