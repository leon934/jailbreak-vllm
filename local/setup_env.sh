#!/bin/bash
# Mac setup. Creates .venv in the repo root with what the data and overlay scripts need.
#   bash local/setup_env.sh                       # uses python3 (3.10+ required)
#   PYTHON=python3.13 bash local/setup_env.sh     # pick another interpreter
#   WITH_ML=1 bash local/setup_env.sh             # also install torch + transformers (large)
# Plain venv, no conda.
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
    echo "conda is active ($CONDA_PREFIX). Run 'conda deactivate' first."
    exit 1
fi
PYPATH="$(command -v "$PY" || true)"
if [[ -z "$PYPATH" ]]; then
    echo "$PY not found."
    exit 1
fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "$PYPATH is older than 3.10 ($("$PY" --version 2>&1)). Try PYTHON=python3.13 bash local/setup_env.sh"
    exit 1
fi
echo "using $PYPATH ($("$PY" --version 2>&1))"

cd "$ROOT"
if [[ ! -x .venv/bin/python ]]; then
    "$PY" -m venv .venv
fi
source .venv/bin/activate
pip install -U pip
pip install numpy pandas pyarrow pillow opencv-python-headless huggingface_hub
if [[ "${WITH_ML:-0}" == "1" ]]; then
    pip install torch torchvision transformers accelerate
fi
mkdir -p data out
echo "done. Next: bash local/download_assets.sh   (then: bash local/run_overlay.sh build)"
