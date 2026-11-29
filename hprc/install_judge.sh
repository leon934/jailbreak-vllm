#!/bin/bash
# Grace login node, no SUs. Installs the StrongREJECT judge (LoRA adapter + google/gemma-2b)
# and peft into the project venv. Gemma is gated: accept its license on Hugging Face and
# `export HF_TOKEN=...` in this shell first (do not paste the token into chat).
set -eo pipefail
PROJ=/scratch/user/leonn/csce477_frames
set +u
source "$PROJ/venv/bin/activate"
export CSCE477_PROJ="$PROJ"
if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "HF_TOKEN is not set. Gemma is gated, so the base-model download will fail without it."
    echo "Run: export HF_TOKEN=<your token>   (then re-run this script)"
    exit 1
fi
pip install --no-cache-dir peft
exec python "$PROJ/code/src/install_judge.py" "$@"
