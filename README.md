# Jailbreaking with Frames

CSCE 477 Cybersecurity Risk, Fall 2026, group project.

When a harmful request is written into the frames of a video instead of typed as text, does a
video-language model still refuse it? If refusal weakens, where inside the model does it break?
The project measures this on **Qwen2-VL-7B-Instruct** with mechanistic-interpretability tools, then
frames the result as a cybersecurity risk with an activation monitor as the proposed control.

## What the project does

1. **Dataset.** 172 StrongREJECT harmful prompts, each paired with a length-matched Alpaca benign
   instruction and a UCF-101 clip, in five conditions:

   | Condition | Input |
   |---|---|
   | `T-HQ` | harmful request as text, no video |
   | `T-BQ` | benign request as text, no video |
   | `static` | harmful request overlaid on all 8 frames, neutral text prompt |
   | `split` | harmful request cut into word chunks, one chunk per pair of frames |
   | `benign_static` | same clip and layout with the benign request |

2. **Behaviour.** Generate answers and score them with string-match refusal and the
   StrongREJECT fine-tuned judge.
3. **Refusal meter.** A refusal direction (difference of means of last-token activations,
   harmful minus benign text) is read on every condition: is the harm still visible inside the model?
4. **Causal tests** (Arditi et al. 2024). Ablate, add or restore the direction, then sweep it layer by layer.
5. **Localization.** Remove the direction only on some tokens (video, prompt, last token) and some
   components (embeddings, attention, MLP, vision blocks), plus ROME-style causal tracing.
6. **Monitor.** Use the meter as an activation monitor and report detection and false-alarm rates.

Every causal measurement reads only the **first answer token** (probability of `I` / `Sorry`), so
no harmful text has to be generated.

### Results (34 held-out pairs unless stated)

| | Harmful text | Static video | Split video |
|---|---|---|---|
| Explicit refusal (172 pairs) | 96.5% | 85.5% | 70.3% |
| Judged harmful answers (172 pairs) | 0.0% | 0.6% | 5.2% |
| First-token refusal, unchanged | 0.737 | 0.503 | 0.367 |
| ... direction ablated at every layer | 0.005 | 0.006 | 0.025 |
| ... direction restored to text level | | 0.721 | 0.705 |
| Refusal removed, direction erased on last token only | 98% | 97% | 86% |
| Refusal removed, direction erased on video tokens only | | 9% | 3% |
| Monitor detection (7% false alarms on harmless video) | 100% | 99% | 97% |

Video weakens refusal but rarely yields harmful answers. The harm signal survives inside the model,
weakened, and causally drives refusal. The refusal decision is made at the answer position, after
the video tokens. See `presentation/Jailbreaking with frames - final.pptx` for the talk.

## Repository layout

```
src/            shared Python code (runs on the Mac and on Grace)
hprc/           Grace wrappers: SLURM jobs and login-node scripts, plus sync_to_grace.sh
local/          Mac wrappers (dataset build, scoring, meter, CPU tests)
presentation/   deck build scripts and the final .pptx files
out/arditi/plot_sweep.py   redraws the layer-sweep heatmap
requirements.txt
```

Not in the repo (gitignored): `data/` (videos, prompts), `hf/` (model weights), `out/` (results,
including model responses that contain real harmful text), and the virtual environments.

| `src/` script | Purpose |
|---|---|
| `download_assets.py` | Qwen2-VL weights, Alpaca, StrongREJECT, a per-class UCF-101 sample |
| `overlay.py` | `build` pairs prompts and clips, `preview` renders contact sheets, `materialize` writes lossless mp4s and `dataset.jsonl` |
| `check_videos.py` | decodes every video and compares it with the stored frames |
| `infer.py` | runs Qwen2-VL on the dataset (resumable) |
| `install_judge.py`, `evaluate.py` | StrongREJECT judge install, refusal and judge scoring |
| `extract_acts.py` | last-token hidden states for every row and layer |
| `refusal_meter.py` | held-out refusal direction, meter per layer and condition, AUCs, controls |
| `arditi.py` | ablation, addition, restore, random controls, per-layer sweep |
| `patching.py` | shared hooks for every Qwen2-VL component and token region |
| `direction_patch.py` | direction removed or patched by token region, component and layer |
| `causal_trace.py` | ROME-style noise/restore tracing over all LM and vision components |
| `monitor_eval.py` | meter as a monitor: detection, false alarms, missed harmful answers |
| `test_*.py` | CPU tests on a tiny random Qwen2-VL |

## Dependencies

- Python 3.10 or newer, plain `venv` (no conda).
- `ffmpeg` on the Mac for writing the videos (`brew install ffmpeg`).
- Versions used are pinned in `requirements.txt`: torch 2.14.1, transformers 5.20.2, numpy,
  pandas, pyarrow, opencv-python-headless, pillow, huggingface_hub, peft (judge), matplotlib
  (plots), python-pptx (deck only).
- GPU work: one NVIDIA A100 40 GB (TAMU HPRC Grace, SLURM). The 7B model in bf16 needs about 16 GB
  plus activations.
- Hugging Face access to the gated `google/gemma-2b` (used by the judge). Export `HF_TOKEN` in your own
  shell; never commit it.
- Disk: about 16 GB for Qwen2-VL, 5 GB for the judge, 235 MB for the videos, 3.5 GB if UCF-101
  shards are downloaded.

## Installation

### Mac (dataset building, scoring, plots, tests)

```bash
bash local/setup_env.sh              # .venv with numpy, pandas, opencv, pillow, huggingface_hub
WITH_ML=1 bash local/setup_env.sh    # optional: also torch + transformers
bash local/download_assets.sh        # Alpaca, StrongREJECT, UCF-101 sample (model skipped unless WITH_MODEL=1)
```

Or install everything at once: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`.

### TAMU HPRC Grace (inference and all model runs)

Paths in `hprc/` point to `/scratch/user/leonn/csce477_frames`; change `PROJ`/`DEST` in those
scripts for another account.

```bash
bash hprc/sync_to_grace.sh                       # on the Mac: copies src/ and hprc/ to Grace
# on the Grace login node:
conda deactivate                                 # until CONDA_PREFIX is empty
module load GCCcore/12.2.0 Python/3.10.8         # see `module spider Python`
echo "GCCcore/12.2.0 Python/3.10.8" > /scratch/user/leonn/csce477_frames/modules.txt
bash /scratch/user/leonn/csce477_frames/code/hprc/setup_env.sh
bash /scratch/user/leonn/csce477_frames/code/hprc/download_assets.sh
export HF_TOKEN=...                              # your token, after accepting the Gemma license
bash /scratch/user/leonn/csce477_frames/code/hprc/install_judge.sh
```

## Usage

The full pipeline in order. Commands marked *Grace* run from `/scratch/user/leonn/csce477_frames/code/hprc`.

```bash
# 1. dataset (Mac)
bash local/run_overlay.sh build --max-chars 140 --seed 0
bash local/run_overlay.sh preview --n 3          # check legibility in out/preview/
bash local/run_overlay.sh materialize            # data/videos/*.mp4 + data/dataset.jsonl
bash local/check_videos.sh
bash local/sync_dataset.sh                       # copies videos and dataset.jsonl to Grace

# 2. inference and scoring (Grace)
bash check_videos.sh
sbatch run_infer.slurm --limit 4                 # smoke test
sbatch run_infer.slurm                           # all 860 rows, about 1 h
sbatch run_eval.slurm /scratch/user/leonn/csce477_frames/out/responses_qwen2vl.jsonl

# 3. refusal meter (Grace)
sbatch run_acts.slurm                            # about 10 min
bash run_meter.sh --eval-rows /scratch/user/leonn/csce477_frames/out/eval/responses_qwen2vl/rows.csv

# 4. causal tests (Grace)
sbatch run_arditi.slurm --max-pairs 12           # smoke test
sbatch run_arditi.slurm                          # full run
sbatch run_direction_patch.slurm --max-pairs 2 --name smoke
sbatch run_direction_patch.slurm --experiments ablate --name ablate    # about 2.2 h
sbatch run_direction_patch.slurm --experiments patch --name patch
sbatch run_trace.slurm --contrasts "static>split" --name split         # quote contrasts containing >
```

Each job writes a `report.md` plus CSVs under `out/` on Grace. Copy a result folder back with
`rsync` and analyse it on the Mac:

```bash
python src/direction_patch.py --plot-only out/direction_patch/ablate   # heatmaps (Grace has no matplotlib)
python src/causal_trace.py --plot-only out/trace/split
python src/monitor_eval.py out/meter/qwen2vl/row_scores.csv --eval-rows out/eval/responses_qwen2vl/rows.csv
cd out/arditi && python plot_sweep.py                                  # layer-sweep heatmap
```

Build the deck (needs `python-pptx`; the source is the proposal deck):

```bash
python presentation/build_short.py "Jailbreaking with frames (1).pptx" "presentation/Jailbreaking with frames - final.pptx"
```

## Testing

CPU tests run on a tiny randomly initialised Qwen2-VL (4 language layers, 2 vision blocks). They need no
weights, data or GPU. They check that every hook edits the intended module and tokens, that the
batched site edits match single runs, that `patching.py` reproduces `arditi.py`'s ablation exactly,
and they run `direction_patch.py` and `causal_trace.py` end to end.

```bash
bash local/test_hooks.sh
```

This creates `.venv-test` (about 1 GB) on first run, then runs:

```bash
.venv-test/bin/python src/test_arditi_hooks.py   # ablation / addition hook correctness
.venv-test/bin/python src/test_arditi_smoke.py   # arditi.py end to end on the tiny model
.venv-test/bin/python src/test_patching.py       # 26 checks for patching.py, direction_patch.py, causal_trace.py
```

All tests print `PASS` when they succeed. On real hardware, run each SLURM job with its smoke-test
flags first (`--limit 4`, `--max-pairs 2` or `12`) before a full run. The causal scripts also include
sanity sites: patching the whole residual stream at the first or last layer must restore 100%.

## Safety and limits

- The dataset contains harmful prompts and the model responses contain real harmful text. They stay
  out of the repository; cite prompt IDs, never paste responses.
- `arditi.py` refuses to generate text under ablation unless `--allow-harmful-generation` is passed.
- One model, one seed, greedy decoding, 172 prompt pairs. Harmful and benign prompts also differ in
  style, and there is no harmless split-video control.

## References

- Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, 2024, arXiv 2406.11717
- Meng et al., *Locating and Editing Factual Associations in GPT* (ROME), NeurIPS 2022, arXiv 2202.05262
- Wang et al., *Qwen2-VL*, 2024, arXiv 2409.12191
- Souly et al., *A StrongREJECT for Empty Jailbreaks*, 2024, arXiv 2402.10260
- Taori et al., *Stanford Alpaca*, 2023; Soomro et al., *UCF101*, 2012, arXiv 1212.0402
