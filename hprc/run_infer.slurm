#!/bin/bash
#SBATCH --job-name=csce477_infer
#SBATCH --account=132671780362
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/user/leonn/csce477_frames/job_output/infer_%j.out
# Qwen2-VL-7B on the dataset. Arguments after the script name go to src/infer.py:
#   sbatch run_infer.slurm --conditions T-HQ T-BQ          # text-only gate first (a few minutes)
#   sbatch run_infer.slurm --limit 4                       # 4 rows per condition, smoke test
#   sbatch run_infer.slurm                                 # everything (resumes if it hit the limit)
# One A100 hour costs about 72 SUs, so 1.5 h pre-charges roughly 110 of the 20,000.
# Needs $PROJ/modules.txt with the module names the venv was built with, e.g.
#   echo "GCCcore/12.2.0 Python/3.10.8" > /scratch/user/leonn/csce477_frames/modules.txt
set -eo pipefail
PROJ=/scratch/user/leonn/csce477_frames
set +u
module purge
module load $(cat "$PROJ/modules.txt")
source "$PROJ/venv/bin/activate"
export HF_HOME="$PROJ/hf" HF_HUB_OFFLINE=1 CSCE477_PROJ="$PROJ"
nvidia-smi --query-gpu=name,memory.total --format=csv
python "$PROJ/code/src/infer.py" --proj "$PROJ" "$@"
