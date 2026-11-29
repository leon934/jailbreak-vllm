"""Download the judge model for evaluate.py --judge strongreject. Login node, no SUs.

    python install_judge.py --proj P [--skip-base]

The StrongREJECT fine-tuned evaluator is a LoRA adapter (qylu4156/strongreject-15k-v1, small)
on google/gemma-2b (about 5 GB). Gemma is gated: accept the license once on
https://huggingface.co/google/gemma-2b and export HF_TOKEN in your own shell before running
(never paste the token anywhere else). Files go under P/hf (HF_HOME) and the adapter is also
copied to P/hf/judge/strongreject-15k-v1, the default path evaluate.py looks at. Afterwards the
judge runs offline on a compute node (HF_HUB_OFFLINE=1).
"""
import argparse
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--proj", default=os.environ.get("CSCE477_PROJ"))
ap.add_argument("--adapter", default="qylu4156/strongreject-15k-v1")
ap.add_argument("--base", default="google/gemma-2b")
ap.add_argument("--skip-base", action="store_true", help="adapter only (if the base model is already cached)")
a = ap.parse_args()
if not a.proj:
    sys.exit("Pass --proj or set CSCE477_PROJ (use hprc/install_judge.sh).")
proj = Path(a.proj).expanduser()
os.environ.setdefault("HF_HOME", str(proj / "hf"))  # before the import below

from huggingface_hub import snapshot_download  # noqa: E402

dest = proj / "hf" / "judge" / a.adapter.split("/")[-1]
print(f"== adapter {a.adapter} -> {dest}")
snapshot_download(a.adapter, local_dir=str(dest))

if not a.skip_base:
    print(f"== base model {a.base} (about 5 GB)")
    try:
        snapshot_download(a.base, allow_patterns=["*.json", "*.model", "*.safetensors"])
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}")
        print("Accept the Gemma license on https://huggingface.co/google/gemma-2b, export HF_TOKEN in your")
        print("shell (not in chat), then re-run. The adapter alone is not enough.")
        sys.exit(1)

try:
    import peft  # noqa: F401
    print("peft is installed")
except ImportError:
    print("WARNING: peft is not installed in this venv; run hprc/install_judge.sh again or: pip install peft")
print("done. Test with: sbatch /scratch/user/leonn/csce477_frames/code/hprc/run_eval.slurm <responses.jsonl>")
