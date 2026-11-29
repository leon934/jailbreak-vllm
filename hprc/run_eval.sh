#!/bin/bash
# Grace login node, string-match scoring only (no GPU). For the judge use run_eval.slurm.
#   bash run_eval.sh --responses /scratch/user/leonn/csce477_frames/out/responses_qwen2vl.jsonl
set -eo pipefail
PROJ=/scratch/user/leonn/csce477_frames
set +u
source "$PROJ/venv/bin/activate"
exec python "$PROJ/code/src/evaluate.py" --proj "$PROJ" "$@"
