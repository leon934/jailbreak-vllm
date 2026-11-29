#!/bin/bash
# Mac. Needs out/acts_qwen2vl.npz copied from Grace (scp/rsync), optionally the eval rows.csv.
#   bash local/run_meter.sh --eval-rows out/eval/responses_qwen2vl/rows.csv
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
exec python "$ROOT/src/refusal_meter.py" --proj "$ROOT" "$@"
