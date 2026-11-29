#!/bin/bash
#SBATCH --job-name=csce477_trace
#SBATCH --account=132671780362
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/user/leonn/csce477_frames/job_output/trace_%j.out
# ROME-style causal tracing over every component (src/causal_trace.py): embeddings, every decoder layer resid/attn/mlp,
# every vision block resid/attn/mlp and the merger, per token region (each frame pair, query, template, last token).
# First-token refusal measures only; no text is generated.
#   sbatch run_trace.slurm --max-pairs 2 --name smoke                       # smoke test (time it: the log prints a minutes-left estimate)
#   sbatch run_trace.slurm --contrasts "static>benign_static" --name benign   # one contrast per job, side by side
#   sbatch run_trace.slurm --contrasts "static>split" --name split
#   sbatch run_trace.slurm --contrasts noise:static noise:split noise:T-HQ --name noise
#   sbatch run_trace.slurm --window 5 --components attn mlp --name win5      # ROME-style windowed attn/mlp restoration
# All defaults = 5 contrasts x 34 test pairs x ~1,200 sites each; NOT timed, my guess is several hours on one A100.
# ALWAYS quote contrasts with > (unquoted, the shell treats > as a redirect). Give each job its own --name or they overwrite.
# Output: /scratch/user/leonn/csce477_frames/out/trace/<name>/ (report.md, CSVs, heatmap PNGs). Heatmaps need matplotlib;
# if it is missing on Grace, copy the folder back and run: python src/causal_trace.py --plot-only out/trace/<name>
# Memory: --batch-size (default 8) copies of the video per forward pass; lower it if the job runs out of GPU memory.
set -eo pipefail
PROJ=/scratch/user/leonn/csce477_frames
set +u
module purge
module load $(cat "$PROJ/modules.txt")
source "$PROJ/venv/bin/activate"
export HF_HOME="$PROJ/hf" HF_HUB_OFFLINE=1 CSCE477_PROJ="$PROJ"
python "$PROJ/code/src/causal_trace.py" --proj "$PROJ" "$@"
