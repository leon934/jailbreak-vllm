#!/bin/bash
# Grace login node (numpy only, about a minute). Usage:
#   bash run_meter.sh --eval-rows /scratch/user/leonn/csce477_frames/out/eval/responses_qwen2vl/rows.csv
set -eo pipefail
PROJ=/scratch/user/leonn/csce477_frames
set +u
module load $(cat "$PROJ/modules.txt")
source "$PROJ/venv/bin/activate"
exec python "$PROJ/code/src/refusal_meter.py" --proj "$PROJ" "$@"
