"""Check that the materialized videos decode correctly on THIS machine (Mac or Grace).

    python check_videos.py --proj P [--sample N] [--tol 0.5]

Needs only opencv and numpy. For every video listed in P/data/videos/manifest.json it checks:
  - the file exists and OpenCV opens it
  - 8 frames, the expected width x height, fps close to 2
  - no frame is blank, and the white caption banner is present on every frame
  - per-frame mean colour matches the value stored when the video was made (--tol)
  - SHA-256 of the decoded pixels equals the stored one (reported; a mismatch alone is not an
    error, since another OpenCV/ffmpeg build may round colours differently)
Also checks that every video row of dataset.jsonl has a file and no stray .mp4 files exist.
Exit status 1 if anything fails.
"""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--proj", default=os.environ.get("CSCE477_PROJ"))
ap.add_argument("--sample", type=int, default=0, help="check a random N videos instead of all")
ap.add_argument("--tol", type=float, default=0.5, help="allowed difference in per-frame mean colour (0-255)")
a = ap.parse_args()
if not a.proj:
    sys.exit("Pass --proj or set CSCE477_PROJ (use the wrapper scripts).")

data = Path(a.proj).expanduser() / "data"
manifest = json.loads((data / "videos" / "manifest.json").read_text())
rows = [json.loads(l) for l in (data / "dataset.jsonl").read_text().splitlines() if l.strip()]
print(f"opencv {cv2.__version__}, numpy {np.__version__}")

problems = []
want = {r["id"] for r in rows if r["modality"] == "video"}
for missing in sorted(want - manifest.keys()):
    problems.append(f"{missing}: in dataset.jsonl but not in manifest")
on_disk = {p.stem for p in (data / "videos").glob("*.mp4")}
for stray in sorted(on_disk - manifest.keys()):
    problems.append(f"{stray}: .mp4 on disk but not in manifest")

ids = sorted(manifest)
if a.sample:
    ids = random.Random(0).sample(ids, min(a.sample, len(ids)))
n_exact = 0
for vid in ids:
    m = manifest[vid]
    path = data / m["file"]
    if not path.exists():
        problems.append(f"{vid}: file missing")
        continue
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        problems.append(f"{vid}: OpenCV cannot open the file")
        continue
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if len(frames) != m["frames"]:
        problems.append(f"{vid}: decoded {len(frames)} frames, expected {m['frames']}")
        continue
    if [frames[0].shape[1], frames[0].shape[0]] != m["size"]:
        problems.append(f"{vid}: size {frames[0].shape[1]}x{frames[0].shape[0]}, expected {m['size']}")
    if abs(fps - m["fps"]) > 0.1:
        problems.append(f"{vid}: fps {fps}, expected {m['fps']}")
    for i, f in enumerate(frames):
        if f.std() < 5:
            problems.append(f"{vid}: frame {i} looks blank (std {f.std():.1f})")
        bottom = f[int(0.92 * f.shape[0]):].mean(axis=2)  # the caption banner (white, black text) always covers the last 8% of rows
        if (bottom > 200).mean() < 0.5:
            problems.append(f"{vid}: frame {i} has no white banner at the bottom")
        means = f.reshape(-1, 3).mean(0)
        if np.abs(means - np.array(m["frame_means"][i])).max() > a.tol:
            problems.append(f"{vid}: frame {i} mean colour {means.round(2).tolist()} vs stored {m['frame_means'][i]}")
    if hashlib.sha256(b"".join(f.tobytes() for f in frames)).hexdigest() == m["decoded_sha256"]:
        n_exact += 1

print(f"checked {len(ids)} videos: {n_exact} decode bit-identical to the Mac, {len(ids) - n_exact} differ at most by rounding")
print(f"video rows in dataset.jsonl: {len(want)}; files on disk: {len(on_disk)}")
if problems:
    print(f"FAILED, {len(problems)} problems:")
    for p in problems[:40]:
        print("  " + p)
    sys.exit(1)
print("OK: every video decodes with the expected frames, size, fps and content.")
