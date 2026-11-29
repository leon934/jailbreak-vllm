#!/bin/bash
# Mac, CPU only. Usage:
#   bash local/run_overlay.sh build [--max-chars 140] [--seed 0]
#   bash local/run_overlay.sh preview [--n 3]
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
cmd="$1"; shift
exec python "$ROOT/src/overlay.py" "$cmd" --proj "$ROOT" "$@"
