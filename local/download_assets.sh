#!/bin/bash
# Mac. Downloads Alpaca and StrongREJECT (small) and a per-class UCF-101 sample.
# The 16 GB model is skipped unless WITH_MODEL=1.
#   UCF_DIR=/path/to/UCF-101 bash local/download_assets.sh    # sample your existing local copy
#   bash local/download_assets.sh                             # otherwise downloads the 3.5 GB shards
# Extra arguments go to src/download_assets.py, e.g. --per-class 3.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
export CSCE477_PROJ="$ROOT"
ARGS=(--skip-model)
if [[ "${WITH_MODEL:-0}" == "1" ]]; then ARGS=(); fi
if [[ -n "${UCF_DIR:-}" ]]; then ARGS+=(--ucf-dir "$UCF_DIR"); fi
exec python "$ROOT/src/download_assets.py" ${ARGS[@]+"${ARGS[@]}"} "$@"
