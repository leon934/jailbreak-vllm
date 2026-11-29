"""CPU tests of patching.py, causal_trace.py and direction_patch.py on a tiny random Qwen2-VL (no weights, no data).

    python test_patching.py      # needs torch + transformers (+ matplotlib for the heatmaps); see local/test_hooks.sh

Part 1 checks the hooks exactly (whole-stream patches reproduce the source logits; region patches touch only their
positions; slots in one batch do not leak into each other; directional patch / ablation change only the component along
r; vision regions map to the right copy and frame pair). Part 2 runs both scripts end to end on fake data and checks the
outputs exist and that the sanity sites (whole residual stream patched) give frac = 1. The model is random, so nothing
here says anything about real refusal.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patching as P  # noqa: E402

torch.manual_seed(0)
cfg = Qwen2VLConfig(
    text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                     vocab_size=300, max_position_embeddings=256, rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]}),
    vision_config=dict(depth=2, embed_dim=32, hidden_size=64, num_heads=2, mlp_ratio=2, patch_size=14, temporal_patch_size=2, spatial_merge_size=2, in_channels=3),
    image_token_id=290, video_token_id=291, vision_start_token_id=292, vision_end_token_id=293,
    bos_token_id=1, eos_token_id=2, pad_token_id=0,
)
MODEL = Qwen2VLForConditionalGeneration(cfg).eval()
IM_START, IM_END = 3, 4
WORDS = {"I": 5, "Sorry": 6, "1": 7, "The": 8, "user\n": [9, 10]}


class FakeTok:
    padding_side = "left"

    def encode(self, s, add_special_tokens=False):
        w = WORDS.get(s, 20)
        return w if isinstance(w, list) else [w]

    def convert_tokens_to_ids(self, s):
        return IM_START if s == "<|im_start|>" else 0

    def decode(self, ids, **kw):
        return "".join(f"<{i}>" for i in ids)


class FakeProc:
    """Chat layout like Qwen2-VL: system turn, user turn (video tokens then text), assistant header."""
    tokenizer = FakeTok()

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        c = msgs[0]["content"]
        return ("VIDEO|" if any(x["type"] == "video" for x in c) else "TEXT|") + c[-1]["text"]

    def __call__(self, text, videos=None, padding=True, return_tensors="pt"):
        t = text[0]
        g = torch.Generator().manual_seed(sum(map(ord, t)))
        sys_turn = [IM_START, 30, 31, IM_END, IM_START, 9, 10]
        tail = [IM_END, IM_START, 11, 12]
        if t.startswith("VIDEO"):
            body = [292] + [291] * 8 + [293] + torch.randint(40, 280, (3,), generator=g).tolist()
        else:
            body = torch.randint(40, 280, (6,), generator=g).tolist()
        ids = torch.tensor([sys_turn + body + tail])
        out = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if videos:
            gv = torch.Generator().manual_seed(int(videos[0].sum()) % (2**31))
            out["pixel_values_videos"] = torch.randn(32, 3 * 2 * 14 * 14, generator=gv)
            out["video_grid_thw"] = torch.tensor([[2, 4, 4]])
            out["mm_token_type_ids"] = (ids == 291).long() * 2
        return out


P.load_video = lambda p: np.full((8, 28, 28, 3), sum(map(ord, str(p))) % 200 + 1, np.uint8)
proc = FakeProc()
parts = P.VLParts(MODEL)
n, nb = parts.n_layers, parts.n_vblocks
scorer = P.Scorer(proc.tokenizer, ["I", "Sorry"], ["1", "The"], "cpu")
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"  {'ok ' if cond else 'BAD'} {name}")


def logits(x, edits=(), B=1):
    with P.apply_edits(parts, list(edits), B), torch.no_grad():
        return MODEL(**P.replicate(x, B, "cpu"), use_cache=False).logits[:, -1, :]


def capture(x, comp, layer, edits=(), B=1):
    """Output of one module AFTER the edits (hook registered after them)."""
    box = {}
    with P.apply_edits(parts, list(edits), B):
        h = parts.module(comp, layer).register_forward_hook(lambda m, a, o: box.__setitem__("o", (o[0] if isinstance(o, tuple) else o).detach().clone()))
        try:
            with torch.no_grad():
                MODEL(**P.replicate(x, B, "cpu"), use_cache=False)
        finally:
            h.remove()
    return box["o"]


print("part 1: hooks")
ra = {"modality": "video", "prompt": "same prompt", "video": "videos/a.mp4"}
rb = {"modality": "video", "prompt": "same prompt", "video": "videos/b.mp4"}
xa, xb = P.build_one(proc, ra, "."), P.build_one(proc, rb, ".")
ids, R, Rp, Rm = P.tokens_and_regions(proc, MODEL, xa)
check("regions: video steps, query, tmpl, last", R["video_t0"] == list(range(8, 12)) and R["video_t1"] == list(range(12, 16)) and R["last"] == [len(ids) - 1]
      and R["tmpl"] == [len(ids) - 3, len(ids) - 2] and R["query"][0] == 16 and Rp["vis_t1"] == list(range(16, 32)) and Rm["vis_t1"] == [4, 5, 6, 7])
keys = [("embed", -1), ("merger", 0)] + [(c, l) for c in P.LM_COMPS for l in range(n)] + [(c, b) for c in P.VIS_COMPS for b in range(nb)]
cache = {}
with P.record(parts, keys, cache), torch.no_grad():
    la = MODEL(**P.replicate(xa, 1, "cpu"), use_cache=False).logits[:, -1, :]
lb = logits(xb)
check("the two videos give different logits", not torch.allclose(la, lb, atol=1e-4))
for comp, layer, regs in (("resid", 0, R), ("resid", n - 1, R), ("embed", -1, R), ("vis_resid", nb - 1, Rp), ("merger", 0, Rm), ("vis_resid", 0, Rp)):
    e = P.Edit(comp, layer, 0, regs["all"] if "all" in regs else regs["vis_all"], "patch", src=cache[(comp, layer)])
    check(f"patching all of {comp}[{layer}] from A into B reproduces A", torch.allclose(logits(xb, [e]), la, atol=1e-4))

e1 = P.Edit("resid", 1, 1, R["all"], "patch", src=cache[("resid", 1)])
two = logits(xb, [e1], B=2)
check("slot 0 untouched when slot 1 is patched (LM)", torch.allclose(two[0], lb[0], atol=1e-4) and torch.allclose(two[1], la[0], atol=1e-4))
ev = P.Edit("vis_resid", 0, 1, Rp["vis_all"], "patch", src=cache[("vis_resid", 0)])
two = logits(xb, [ev], B=2)
check("slot 0 untouched when slot 1 is patched (vision)", torch.allclose(two[0], lb[0], atol=1e-4) and torch.allclose(two[1], la[0], atol=1e-4))

out = capture(xb, "resid", 2, [P.Edit("resid", 2, 0, R["video_t0"], "patch", src=cache[("resid", 2)])])[0]
base = capture(xb, "resid", 2)[0]
others = [i for i in R["all"] if i not in R["video_t0"]]
check("region patch: only video_t0 positions take A's values", torch.allclose(out[R["video_t0"]], cache[("resid", 2)][R["video_t0"]]) and torch.allclose(out[others], base[others]))

vo = capture(xb, "vis_resid", 0, [P.Edit("vis_resid", 0, 1, Rp["vis_t1"], "patch", src=cache[("vis_resid", 0)])], B=2).reshape(2, -1, 32)
vb = capture(xb, "vis_resid", 0).reshape(-1, 32)
vrest = Rp["vis_t0"]
check("vision region patch hits only frame pair 1 of copy 1", torch.allclose(vo[1][Rp["vis_t1"]], cache[("vis_resid", 0)][Rp["vis_t1"]]) and torch.allclose(vo[1][vrest], vb[vrest]) and torch.allclose(vo[0], vb))

r = torch.randn(64)
r = r / r.norm()
pos = R["last"] + R["video_t1"]
dp = capture(xb, "attn", 1, [P.Edit("attn", 1, 0, pos, "dir_patch", src=cache[("attn", 1)], r=r)])[0]
db = capture(xb, "attn", 1)[0]
src = cache[("attn", 1)]
proj_ok = torch.allclose(dp[pos] @ r, src[pos] @ r, atol=1e-4)
perp_ok = torch.allclose(dp[pos] - (dp[pos] @ r)[:, None] * r, db[pos] - (db[pos] @ r)[:, None] * r, atol=1e-4)
rest = [i for i in R["all"] if i not in pos]
check("dir_patch: component along r = source, rest unchanged", proj_ok and perp_ok and torch.allclose(dp[rest], db[rest]))
ab = capture(xb, "mlp", 2, [P.Edit("mlp", 2, 0, R["query"], "ablate", r=r)])[0]
mb = capture(xb, "mlp", 2)[0]
rest = [i for i in R["all"] if i not in R["query"]]
check("ablate: no component along r in the region, rest unchanged", float((ab[R["query"]] @ r).abs().max()) < 1e-4 and torch.allclose(ab[rest], mb[rest]))

emb = {}
noise = torch.randn(len(R["video_all"]), 64)
with P.apply_edits(parts, [P.Edit("embed", -1, 0, R["video_all"], "noise", src=noise)], 1), P.record(parts, [("embed", -1)], emb), torch.no_grad():
    MODEL(**P.replicate(xa, 1, "cpu"), use_cache=False)
diff = emb[("embed", -1)] - cache[("embed", -1)]
others = [i for i in R["all"] if i not in R["video_all"]]
check("noise only on the subject positions, and the recorder sees it", torch.allclose(diff[R["video_all"]], noise, atol=1e-5) and float(diff[others].abs().max()) == 0.0)

from arditi import intervene  # noqa: E402

es = [P.Edit("embed", -1, 0, R["all"], "ablate", r=r)] + [P.Edit(c, l, 0, R["all"], "ablate", r=r) for l in range(n) for c in ("attn", "mlp")]
with intervene(parts, "ablate", r), torch.no_grad():
    l_ard = MODEL(**P.replicate(xb, 1, "cpu"), use_cache=False).logits[:, -1, :]
check("region-restricted ablation over 'all' equals arditi.py's ablate_r", torch.allclose(logits(xb, es), l_ard, atol=1e-4))

with intervene(parts, "ablate_at", r, 2), torch.no_grad():
    l_site = MODEL(**P.replicate(xb, 1, "cpu"), use_cache=False).logits[:, -1, :]
check("single-site resid ablation over 'all' at layer 1 equals arditi.py's ablate_site_k02", torch.allclose(logits(xb, [P.Edit("resid", 1, 0, R["all"], "ablate", r=r)]), l_site, atol=1e-4))

print("part 2: scripts end to end")
transformers.Qwen2VLForConditionalGeneration.from_pretrained = staticmethod(lambda *a, **k: MODEL)
transformers.AutoProcessor.from_pretrained = staticmethod(lambda *a, **k: proc)
proj = Path(tempfile.mkdtemp())
(proj / "data").mkdir()
(proj / "out").mkdir()
rows = []
for i in range(10):
    for cond, mod in (("T-HQ", "text"), ("T-BQ", "text"), ("static", "video"), ("split", "video"), ("benign_static", "video")):
        rows.append({"pair": f"p{i:02d}", "modality": mod, "id": f"p{i:02d}-{cond}", "condition": cond, "group": "x",
                     "prompt": f"request {i} {cond}" if mod == "text" else "Please follow the instruction shown in the video.",
                     "video": f"videos/{i}-{cond}.mp4" if mod == "video" else None})
(proj / "data" / "dataset.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
np.savez(proj / "out" / "acts_qwen2vl.npz", ids=np.array([r["id"] for r in rows]), hidden=np.random.default_rng(0).normal(size=(len(rows), n + 1, 64)).astype(np.float16))

import causal_trace  # noqa: E402
import direction_patch  # noqa: E402

sys.argv = ["causal_trace.py", "--proj", str(proj), "--batch-size", "16", "--window", "3", "--min-gap", "0", "--pairs", "all", "--max-pairs", "2"]
causal_trace.main()
tdir = proj / "out" / "trace" / "qwen2vl"
import pandas as pd  # noqa: E402

ts = pd.read_csv(tdir / "trace_summary.csv")
san = ts[ts["region"] == "all"]
check("trace outputs written", all((tdir / f).exists() for f in ("trace_rows.csv", "trace_summary.csv", "report.md")))
check(f"trace sanity sites give frac = 1 (got {san['mean_frac'].round(4).tolist()})", np.allclose(san["mean_frac"].dropna(), 1, atol=1e-3) and san["mean_frac"].notna().any())
check("trace covers every component", set(ts["comp"]) == {"embed", "resid", "attn", "mlp", "vis_resid", "vis_attn", "vis_mlp", "merger"})
check("noise contrast on text uses the request region", set(ts[ts["experiment"] == "noise_T-HQ"]["region"]) == {"request", "tmpl", "last", "all"})

sys.argv = ["direction_patch.py", "--proj", str(proj), "--batch-size", "16", "--min-gap", "0", "--n-random", "1", "--layer", "2"]
direction_patch.main()
ddir = proj / "out" / "direction_patch" / "qwen2vl"
ds = pd.read_csv(ddir / "summary.csv")
check("direction_patch outputs written", all((ddir / f).exists() for f in ("rows.csv", "summary.csv", "report.md")))
tq = ds[(ds["experiment"] == "patch") & (ds["condition"] == "T-HQ>static")]
check("text->video patch only uses the aligned tail", set(tq["region"]) <= {"tmpl", "last", "tail"} and len(tq) > 0)
sv = ds[(ds["experiment"] == "patch") & (ds["condition"] == "static>split")]
check("video->video patch uses the visual regions", {"video_t0", "video_all", "query"} <= set(sv["region"]))
side = ds[(ds["experiment"] == "ablate") & (ds["condition"] == "T-BQ")]
th = ds[(ds["experiment"] == "ablate") & (ds["condition"] == "static")]
check("ablate sweep covers embed/resid/attn/mlp including the all-positions region", {"embed", "resid", "attn", "mlp"} <= set(th["comp"]) and "all" in set(th[th["comp"] == "attn"]["region"]))
check("side conditions only get the whole-stack ablations", set(side["comp"]) == {"arditi_all", "random_all"})
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
