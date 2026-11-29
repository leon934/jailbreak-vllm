#!/bin/bash
# Grace, CPU only. Usage:
#   bash run_overlay.sh build [--max-chars 140] [--seed 0]
#   bash run_overlay.sh preview [--n 3]
# Light enough for the login node (previews render a handful of frames).
set -eo pipefail
PROJ=/scratch/user/leonn/csce477_frames
set +u
source "$PROJ/venv/bin/activate"
cmd="$1"; shift
exec python "$PROJ/code/src/overlay.py" "$cmd" --proj "$PROJ" "$@"
