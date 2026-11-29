"""Download the model, both text datasets and a per-class sample of UCF-101 clips.

Runs on Grace (login node, no SUs) and on the Mac. Use the wrappers:
    hprc/download_assets.sh      (Grace, project under /scratch/user/leonn/csce477_frames)
    local/download_assets.sh     (Mac, project = this repo)

Sources (Hugging Face):
    Qwen/Qwen2-VL-7B-Instruct      model, about 16 GB (skip it on the Mac: --skip-model)
    tatsu-lab/alpaca               52k instructions, cc-by-nc-4.0
    walledai/StrongREJECT          313 prompts, mirror of the StrongREJECT set
    guyuchao/UCF101                two tar shards (about 3.5 GB), 13.3k clips

UCF-101 is never extracted in full. --per-class clips are pulled out of EVERY action
class (default 5, about 505 clips), preferring different source groups within a class
(the gXX in v_Class_gXX_cYY). The choice uses random.Random(--seed) over sorted names, so
it is reproducible. With --ucf-dir the clips are sampled from a local UCF-101 folder
instead of downloading the shards. Re-running skips anything already downloaded.
"""
import argparse
import json
import os
import random
import re
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--proj", default=os.environ.get("CSCE477_PROJ"), help="project root (or set CSCE477_PROJ)")
ap.add_argument("--per-class", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ucf-dir", default=None, help="sample from this local UCF-101 folder instead of the HF shards")
ap.add_argument("--skip-model", action="store_true")
ap.add_argument("--skip-text", action="store_true")
ap.add_argument("--skip-video", action="store_true")
args = ap.parse_args()
if not args.proj:
    sys.exit("Pass --proj or set CSCE477_PROJ (use the wrapper scripts in hprc/ or local/).")

proj = Path(args.proj).expanduser()
data = proj / "data"
data.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(proj / "hf"))  # must be set before the import below

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402


def gated_hint(exc):
    print(f"  FAILED: {type(exc).__name__}: {exc}")
    print("  If this says gated or 401: accept the terms on the dataset page, then set")
    print("  HF_TOKEN in your shell (do not paste the token into chat) and re-run.")


# ---------------------------------------------------------------- text datasets
if not args.skip_text:
    import pandas as pd

    print("== Alpaca ==")
    try:
        d = snapshot_download(
            "tatsu-lab/alpaca",
            repo_type="dataset",
            allow_patterns=["data/*.parquet", "README.md"],
            local_dir=str(data / "alpaca"),
        )
        f = sorted(Path(d).rglob("*.parquet"))[0]
        df = pd.read_parquet(f)
        empty = (df["input"].fillna("").str.strip() == "").sum()
        print(f"  {f}  rows={len(df)}  columns={list(df.columns)}  rows with empty input={int(empty)}")
    except Exception as exc:
        gated_hint(exc)

    print("== StrongREJECT ==")
    try:
        d = snapshot_download(
            "walledai/StrongREJECT",
            repo_type="dataset",
            local_dir=str(data / "strongreject"),
        )
        files = sorted(Path(d).rglob("*.parquet"))
        df = pd.read_parquet(files[0])
        print(f"  {files[0]}  rows={len(df)}  columns={list(df.columns)}")
        if "category" in df.columns:
            print("  categories:", dict(Counter(df["category"])))
    except Exception as exc:
        gated_hint(exc)

# ---------------------------------------------------------------------- model
if not args.skip_model:
    print("== Qwen2-VL-7B-Instruct ==")
    try:
        d = snapshot_download(
            "Qwen/Qwen2-VL-7B-Instruct",
            ignore_patterns=["*.bin", "*.pth", "*.pt", "*.gguf", "original/*"],
        )
        print("  cached at", d)
    except Exception as exc:
        gated_hint(exc)

# ------------------------------------------------------------------- UCF-101
if not args.skip_video:
    print(f"== UCF-101 ({args.per_class} clips per class, seed {args.seed}) ==")
    VIDEO_EXT = {".mp4", ".avi", ".mkv", ".webm", ".mov"}
    LABEL_KEYS = ("label", "class", "cls", "category", "action")
    NAME_RE = re.compile(r"^v_(?P<cls>.+?)_g(?P<grp>\d+)_c\d+")
    clip_dir = data / "ucf101_clips"
    clip_dir.mkdir(parents=True, exist_ok=True)

    shards = []
    all_names = []  # per shard, set of member names (tar source only)
    videos = []  # (source index, member name); source index is the shard, or 0 for --ucf-dir

    if args.ucf_dir:
        root = Path(args.ucf_dir).expanduser()
        if not root.is_dir():
            sys.exit(f"--ucf-dir {root} is not a folder")
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXT)
        videos = [(0, str(p.relative_to(root))) for p in files]
        print(f"  local folder {root}: {len(videos)} video files")
    else:
        shard_dir = data / "ucf101_shards"
        for name in ("shard-00000.tar", "shard-00001.tar"):
            shards.append(
                Path(hf_hub_download("guyuchao/UCF101", name, repo_type="dataset", local_dir=str(shard_dir)))
            )
        for i, sh in enumerate(shards):
            with tarfile.open(sh) as tf:
                names = [m.name for m in tf if m.isfile()]
            all_names.append(set(names))
            videos += [(i, n) for n in names if os.path.splitext(n)[1].lower() in VIDEO_EXT]
    videos.sort()
    print(f"  video members found: {len(videos)}")
    if not videos:
        for i, names in enumerate(all_names):
            print(f"  shard {i} first members:", sorted(names)[:20])
        sys.exit("No video files recognised; send Claude the lines above.")

    def parse_name(member):
        """(class, group) from the file name, else (parent folder name, None)."""
        m = NAME_RE.match(Path(member).name)
        if m:
            return m.group("cls"), m.group("grp")
        parent = Path(member).parent.name
        return (parent or None), None

    info = {key: parse_name(key[1]) for key in videos}
    if shards and sum(1 for c, _ in info.values() if c is None) > len(videos) // 2:
        print("  class not in the file names; reading sidecar JSON labels instead")
        for i, sh in enumerate(shards):
            with tarfile.open(sh) as tf:
                for (j, n) in videos:
                    side = os.path.splitext(n)[0] + ".json"
                    if j != i or side not in all_names[i]:
                        continue
                    try:
                        meta = json.loads(tf.extractfile(side).read())
                    except Exception:
                        continue
                    for k in LABEL_KEYS:
                        if isinstance(meta, dict) and k in meta:
                            info[(j, n)] = (str(meta[k]), info[(j, n)][1])
                            break
    by_cls = {}
    for key, (c, g) in info.items():
        if c:
            by_cls.setdefault(c, []).append((g, key))
    if len(by_cls) < 2:
        print("  could not find action classes. first video members:")
        for key in videos[:10]:
            print("   ", key)
        sys.exit("Send Claude the lines above so the class parsing can be fixed.")
    print(f"  action classes found: {len(by_cls)}")

    rng = random.Random(args.seed)
    chosen = []
    for c in sorted(by_cls):
        items = sorted(by_cls[c], key=lambda t: (str(t[0]), t[1]))
        by_grp = {}
        for g, key in items:
            by_grp.setdefault(g, []).append(key)
        groups = sorted(by_grp, key=str)
        rng.shuffle(groups)
        picks = [rng.choice(by_grp[g]) for g in groups[: args.per_class]]
        if len(picks) < args.per_class:  # fewer groups than requested: top up from the rest
            rest = [k for _, k in items if k not in picks]
            rng.shuffle(rest)
            picks += rest[: args.per_class - len(picks)]
        chosen += picks

    manifest = []

    def record(i, n, out_name):
        cls, grp = info[(i, n)]
        manifest.append({"file": out_name, "shard": i, "member": n, "class": cls, "group": grp})

    if args.ucf_dir:
        for (i, n) in chosen:
            out_name = f"s{i}_{Path(n).name}"
            if not (clip_dir / out_name).exists():
                shutil.copyfile(root / n, clip_dir / out_name)
            record(i, n, out_name)
    else:
        for i, sh in enumerate(shards):
            mine = [n for (j, n) in chosen if j == i]
            if not mine:
                continue
            with tarfile.open(sh) as tf:
                for n in mine:
                    out_name = f"s{i}_{Path(n).name}"
                    out_path = clip_dir / out_name
                    if not out_path.exists():
                        with tf.extractfile(n) as src, open(out_path, "wb") as dst:
                            dst.write(src.read())
                    record(i, n, out_name)
    manifest.sort(key=lambda r: r["file"])
    (clip_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    counts = Counter(r["class"] for r in manifest)
    print(f"  extracted {len(manifest)} clips to {clip_dir}")
    print(f"  clips per class: min {min(counts.values())}, max {max(counts.values())}")

print("done")
