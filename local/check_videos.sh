#!/bin/bash
# Mac. Same check as hprc/check_videos.sh, run before copying the dataset to Grace.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
exec python "$ROOT/src/check_videos.py" --proj "$ROOT" "$@"
