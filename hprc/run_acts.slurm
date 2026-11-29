#!/bin/bash
#SBATCH --job-name=csce477_acts
#SBATCH --account=132671780362
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/user/leonn/csce477_frames/job_output/acts_%j.out
# Last-token hidden states of Qwen2-VL for all 860 rows (forward passes only, no generation).
#   sbatch run_acts.slurm --limit 4     # smoke test
#   sbatch run_acts.slurm               # everything, about 10 minutes
# Output: /scratch/user/leonn/csce477_frames/out/acts_qwen2vl.npz (about 180 MB)
set -eo pipefail
PROJ=/scratch/user/leonn/csce477_frames
set +u
module purge
module load $(cat "$PROJ/modules.txt")
source "$PROJ/venv/bin/activate"
export HF_HOME="$PROJ/hf" HF_HUB_OFFLINE=1 CSCE477_PROJ="$PROJ"
python "$PROJ/code/src/extract_acts.py" --proj "$PROJ" "$@"
