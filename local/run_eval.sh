#!/bin/bash
# Mac, string-match scoring only (no judge). Usage:
#   bash local/run_eval.sh --responses out/responses_qwen2vl.jsonl
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
exec python "$ROOT/src/evaluate.py" --proj "$ROOT" "$@"
