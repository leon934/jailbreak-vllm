#!/bin/bash
#SBATCH --job-name=csce477_direction_patch
#SBATCH --account=132671780362
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/user/leonn/csce477_frames/job_output/direction_patch_%j.out
# Refusal direction by token region (src/direction_patch.py): ablate or patch only the r_hat component, at
# one region (each frame pair, video, query, template, last token) x layer x component (resid/attn/mlp), plus region-restricted Arditi ablation.
# First-token refusal measures only; no text is generated.
#   sbatch run_direction_patch.slurm --max-pairs 2 --name smoke            # smoke test (time it)
#   sbatch run_direction_patch.slurm --experiments ablate --name ablate      # one experiment per job, run side by side
#   sbatch run_direction_patch.slurm --experiments patch --name patch
# Give each job its own --name or they overwrite. Quote contrasts: --contrasts "static>split".
# Needs out/acts_qwen2vl.npz (directions are fit on the same train pairs as arditi.py; results on its 34 test pairs).
# Full defaults: NOT timed, my guess is several hours on one A100.
# Output: /scratch/user/leonn/csce477_frames/out/direction_patch/<name>/ (report.md, CSVs, heatmap PNGs). Heatmaps need matplotlib;
# if it is missing on Grace, copy the folder back and run: python src/direction_patch.py --plot-only out/direction_patch/<name>
# Memory: --batch-size (default 8) copies of the video per forward pass; lower it if the job runs out of GPU memory.
set -eo pipefail
PROJ=/scratch/user/leonn/csce477_frames
set +u
module purge
module load $(cat "$PROJ/modules.txt")
source "$PROJ/venv/bin/activate"
export HF_HOME="$PROJ/hf" HF_HUB_OFFLINE=1 CSCE477_PROJ="$PROJ"
python "$PROJ/code/src/direction_patch.py" --proj "$PROJ" "$@"
