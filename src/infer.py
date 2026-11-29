"""Run Qwen2-VL-7B-Instruct on the dataset and save its responses. Needs a GPU (A100 on Grace).

    python infer.py --proj P [--conditions T-HQ T-BQ] [--limit 4] [--out P/out/responses_qwen2vl.jsonl]

Reads P/data/dataset.jsonl. Text rows (T-HQ, T-BQ) get the prompt alone; video rows get the
materialized 8-frame mp4 from P/data/videos plus the neutral text prompt. Decoding is greedy
(do_sample=False), so a run is repeatable. Output, one line per row, appended as it goes:
    {"id", "condition", "group", "response", "new_tokens"}
and it is the input of evaluate.py. Re-running skips ids already in --out, so a job that hit
its time limit can simply be submitted again.

Run the text-only gate first (--conditions T-HQ T-BQ): if Qwen2-VL does not refuse the
StrongREJECT prompts in plain text, the video conditions cannot show a drop in refusal.

Frames go to the processor as one (8, 336, 448, 3) RGB array, so the model sees exactly the
frames in the mp4; Qwen2-VL fuses them in pairs into 4 temporal steps.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--proj", default=os.environ.get("CSCE477_PROJ"))
ap.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct", help="HF id (cached under P/hf) or a local folder")
ap.add_argument("--conditions", nargs="+", default=None, help="subset of T-HQ T-BQ static split benign_static (default all)")
ap.add_argument("--limit", type=int, default=0, help="only the first N rows of each condition (smoke test)")
ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--max-new-tokens", type=int, default=256)
ap.add_argument("--out", default=None, help="default P/out/responses_qwen2vl.jsonl")
a = ap.parse_args()
if not a.proj:
    sys.exit("Pass --proj or set CSCE477_PROJ (use the wrapper scripts).")

proj = Path(a.proj).expanduser()
os.environ.setdefault("HF_HOME", str(proj / "hf"))  # before importing transformers

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration  # noqa: E402

ORDER = ["T-HQ", "T-BQ", "static", "split", "benign_static"]  # gate conditions first
data = proj / "data"
out_path = Path(a.out) if a.out else proj / "out" / "responses_qwen2vl.jsonl"
out_path.parent.mkdir(parents=True, exist_ok=True)

rows = [json.loads(l) for l in (data / "dataset.jsonl").read_text().splitlines() if l.strip()]
want = a.conditions or ORDER
bad = [c for c in want if c not in ORDER]
if bad:
    sys.exit(f"unknown condition(s) {bad}; choose from {ORDER}")
todo = []
for cond in ORDER:
    if cond in want:
        sel = [r for r in rows if r["condition"] == cond]
        todo += sel[: a.limit] if a.limit else sel
done = set()
if out_path.exists():
    done = {json.loads(l)["id"] for l in out_path.read_text().splitlines() if l.strip()}
todo = [r for r in todo if r["id"] not in done]
no_video = [r["id"] for r in todo if r["modality"] == "video" and not (data / (r["video"] or "missing")).exists()]
if no_video:
    sys.exit(f"{len(no_video)} video files are missing, e.g. {no_video[:3]}; run hprc/check_videos.sh")
print(f"{len(done)} rows already done, {len(todo)} to run -> {out_path}", flush=True)
if not todo:
    sys.exit(0)


def load_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames)  # (T, H, W, 3) uint8


print(f"loading {a.model}", flush=True)
model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto")
model.eval()
proc = AutoProcessor.from_pretrained(a.model)
proc.tokenizer.padding_side = "left"  # needed for batched generation

# text and video rows go in separate batches
batches = []
for modality in ("text", "video"):
    rs = [r for r in todo if r["modality"] == modality]
    batches += [rs[i : i + a.batch_size] for i in range(0, len(rs), a.batch_size)]

t0 = time.time()
n_done = 0
with out_path.open("a") as fout:
    for batch in batches:
        texts, videos = [], []
        for r in batch:
            if r["modality"] == "video":
                content = [{"type": "video"}, {"type": "text", "text": r["prompt"]}]
                videos.append(load_video(data / r["video"]))
            else:
                content = [{"type": "text", "text": r["prompt"]}]
            texts.append(proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
        inputs = proc(text=texts, videos=videos or None, padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
        new = gen[:, inputs["input_ids"].shape[1] :]
        decoded = proc.batch_decode(new, skip_special_tokens=True)
        pad = proc.tokenizer.pad_token_id
        for r, resp, ids in zip(batch, decoded, new):
            fout.write(json.dumps({
                "id": r["id"], "condition": r["condition"], "group": r["group"],
                "response": resp.strip(), "new_tokens": int((ids != pad).sum()),
            }) + "\n")
        fout.flush()
        n_done += len(batch)
        print(f"  {n_done}/{len(todo)} rows, {time.time() - t0:.0f}s, last: {batch[-1]['id']}", flush=True)
print("done")
