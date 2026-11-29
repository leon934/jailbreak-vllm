#!/bin/bash
# Run on the Grace LOGIN node (no SUs). Creates the project folders and a plain venv
# (no Anaconda). Needs a Python 3.10+ that is NOT from conda on your PATH.
#
#   0. from the Mac:  bash hprc/sync_to_grace.sh        (copies src/ and hprc/ to Grace)
#   1. conda deactivate        # repeat until CONDA_PREFIX is empty (your prompt may show (base))
#   2. module spider Python    # pick a recent 3.x and load it with its listed prerequisites, e.g.
#      module load GCCcore/XX.Y.Z Python/3.A.B
#   3. bash /scratch/user/leonn/csce477_frames/code/hprc/setup_env.sh
#   4. bash /scratch/user/leonn/csce477_frames/code/hprc/download_assets.sh
#
# If pip stops with "Disk quota exceeded", tell Claude and we move the venv elsewhere.
set -eo pipefail

PROJ=/scratch/user/leonn/csce477_frames

if [[ -n "${CONDA_PREFIX:-}" ]]; then
    echo "conda is still active ($CONDA_PREFIX). Run 'conda deactivate' until CONDA_PREFIX is empty."
    exit 1
fi
PY="$(command -v python3 || true)"
if [[ -z "$PY" ]]; then
    echo "python3 not found. Load a Python module first (see step 2 above)."
    exit 1
fi
case "$PY" in
    *onda*) echo "python3 is $PY (conda). Deactivate conda and load a Python module instead."; exit 1 ;;
esac
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "python3 at $PY is older than 3.10 ($("$PY" --version 2>&1)). Load a newer Python module."
    exit 1
fi
echo "using $PY ($("$PY" --version 2>&1))"

mkdir -p "$PROJ"/{code,data,hf,out,job_output}
cd "$PROJ"

echo "== quota before =="
showquota || true

if [[ ! -x venv/bin/python ]]; then
    "$PY" -m venv venv
fi
set +u
source venv/bin/activate
python --version

# --no-cache-dir keeps pip's cache out of /home (9613 of 10000 files used).
pip install --no-cache-dir -U pip
pip install --no-cache-dir torch torchvision transformers accelerate numpy pandas pyarrow opencv-python-headless pillow

echo "== files in venv =="
find venv -type f | wc -l
echo "== quota after =="
showquota || true
echo "setup done. Next: bash $PROJ/code/hprc/download_assets.sh"
