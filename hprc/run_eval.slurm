#!/bin/bash
#SBATCH --job-name=csce477_eval
#SBATCH --account=132671780362
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/user/leonn/csce477_frames/job_output/eval_%j.out
# Scores a responses file with the StrongREJECT judge (Gemma-2B, about 5 GB in bf16).
#   sbatch run_eval.slurm /scratch/user/leonn/csce477_frames/out/responses_qwen2vl.jsonl
# 860 short responses take a few minutes; the 30 minute limit keeps the SU pre-charge small.
set -eo pipefail
PROJ=/scratch/user/leonn/csce477_frames
set +u
module purge
module load $(cat "$PROJ/modules.txt")   # module names the venv was built with, see run_infer.slurm
source "$PROJ/venv/bin/activate"
export HF_HOME="$PROJ/hf" HF_HUB_OFFLINE=1
python "$PROJ/code/src/evaluate.py" --proj "$PROJ" --responses "$1" --judge strongreject "${@:2}"
