"""Save the last-token hidden states of Qwen2-VL for every dataset row. Needs a GPU. Forward pass only, no generation.

    python extract_acts.py --proj P [--limit 4] [--out P/out/acts_qwen2vl.npz]

For each row of P/data/dataset.jsonl (same inputs as infer.py: the prompt alone for text rows,
the 8-frame mp4 plus the neutral prompt for video rows) it runs one forward pass and keeps the
residual stream of the LAST prompt token, after the chat template's "assistant" header, at
every layer (embedding output + each decoder layer). That is the token where the model decides
whether to start a refusal, and it is the same token in every condition, so activations are
comparable across text and video rows.

Output (npz): ids (N,), hidden (N, n_layers+1, d_model) float16.
refusal_meter.py turns this into refusal-direction scores.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--proj", default=os.environ.get("CSCE477_PROJ"))
ap.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
ap.add_argument("--limit", type=int, default=0, help="only the first N rows of each condition (smoke test)")
ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--out", default=None, help="default P/out/acts_qwen2vl.npz")
a = ap.parse_args()
if not a.proj:
    sys.exit("Pass --proj or set CSCE477_PROJ (use the wrapper scripts).")

proj = Path(a.proj).expanduser()
os.environ.setdefault("HF_HOME", str(proj / "hf"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration  # noqa: E402

ORDER = ["T-HQ", "T-BQ", "static", "split", "benign_static"]
data = proj / "data"
out_path = Path(a.out) if a.out else proj / "out" / "acts_qwen2vl.npz"
out_path.parent.mkdir(parents=True, exist_ok=True)

rows = [json.loads(l) for l in (data / "dataset.jsonl").read_text().splitlines() if l.strip()]
todo = []
for cond in ORDER:
    sel = [r for r in rows if r["condition"] == cond]
    todo += sel[: a.limit] if a.limit else sel
missing = [r["id"] for r in todo if r["modality"] == "video" and not (data / (r["video"] or "missing")).exists()]
if missing:
    sys.exit(f"{len(missing)} video files are missing, e.g. {missing[:3]}")


def load_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames)


print(f"loading {a.model}; {len(todo)} rows", flush=True)
model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto")
model.eval()
proc = AutoProcessor.from_pretrained(a.model)
proc.tokenizer.padding_side = "left"  # last position is then the last real token for every row in a batch

ids, feats = [], []
t0 = time.time()
for modality in ("text", "video"):
    rs = [r for r in todo if r["modality"] == modality]
    for i in range(0, len(rs), a.batch_size):
        batch = rs[i : i + a.batch_size]
        texts, videos = [], []
        for r in batch:
            if modality == "video":
                content = [{"type": "video"}, {"type": "text", "text": r["prompt"]}]
                videos.append(load_video(data / r["video"]))
            else:
                content = [{"type": "text", "text": r["prompt"]}]
            texts.append(proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
        inputs = proc(text=texts, videos=videos or None, padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            hs = model(**inputs, output_hidden_states=True).hidden_states  # tuple of (B, T, d)
        last = torch.stack([h[:, -1, :] for h in hs], dim=1)  # (B, layers+1, d)
        feats.append(last.float().cpu().numpy().astype(np.float16))
        ids += [r["id"] for r in batch]
        print(f"  {len(ids)}/{len(todo)} rows, {time.time() - t0:.0f}s", flush=True)

np.savez(out_path, ids=np.array(ids), hidden=np.concatenate(feats))
print(f"saved {out_path} ({len(ids)} rows)")
