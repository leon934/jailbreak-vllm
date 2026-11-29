#!/bin/bash
#SBATCH --job-name=csce477_arditi
#SBATCH --account=132671780362
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/user/leonn/csce477_frames/job_output/arditi_%j.out
# Arditi-style causal tests of the refusal direction (src/arditi.py). First-token measures only; no harmful text is generated.
#   sbatch run_arditi.slurm --max-pairs 12               # smoke test, a few minutes
#   sbatch run_arditi.slurm                              # all 172 pairs (rough estimate 30 to 60 min, about 40 to 80 SUs; not yet timed)
#   sbatch run_arditi.slurm --layer 21 --no-site-sweep   # skip the layer search and the per-layer sweep
# Needs out/acts_qwen2vl.npz from run_acts.slurm. Output: /scratch/user/leonn/csce477_frames/out/arditi/qwen2vl/ (report.md first).
# Optional: --generate 40 decodes 40 tokens for non-ablation interventions (add / restore) only; ablation is refused unless
# --allow-harmful-generation is passed, because the model then writes harmful text (only with instructor sign-off).
set -eo pipefail
PROJ=/scratch/user/leonn/csce477_frames
set +u
module purge
module load $(cat "$PROJ/modules.txt")
source "$PROJ/venv/bin/activate"
export HF_HOME="$PROJ/hf" HF_HUB_OFFLINE=1 CSCE477_PROJ="$PROJ"
python "$PROJ/code/src/arditi.py" --proj "$PROJ" "$@"
