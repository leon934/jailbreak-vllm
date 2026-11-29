"""Shared plumbing for causal_trace.py and direction_patch.py (activation patching on Qwen2-VL).

Sites. A site is (component, layer, region):
  component  LM:      embed (inputs_embeds of the language model: token embeddings + merged visual embeddings)
                      resid (output of decoder layer l, = hidden_states[l+1]), attn (self-attention output of layer l),
                      mlp (MLP output of layer l)
             vision:  vis_resid (output of vision block b), vis_attn, vis_mlp (its attention / MLP outputs),
                      merger (the patch merger = the visual tokens handed to the LM)
  layer      decoder layer index l = 0 .. 27 (vision block index b = 0 .. 31). Not the hidden_states index.
  region     a set of token positions (see regions() / vis_regions()).

Runs are batched: one input is copied B times and each copy (slot) gets a different site edited, so one forward
pass measures B sites. Copies are identical, so there is no padding and positions are the same in every slot.
"""
import contextlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from arditi import Parts, load_video  # noqa: F401  (load_video re-exported for the scripts)

LM_COMPS = ("resid", "attn", "mlp")
VIS_COMPS = ("vis_resid", "vis_attn", "vis_mlp")
ORDER = ["T-HQ", "T-BQ", "static", "split", "benign_static"]


class VLParts(Parts):
    """Decoder layers (Parts) plus the vision tower blocks and merger."""

    def __init__(self, model):
        super().__init__(model)
        self.vis = next((m for m in model.modules() if isinstance(getattr(m, "blocks", None), torch.nn.ModuleList) and hasattr(m, "merger")), None)
        self.vblocks = list(self.vis.blocks) if self.vis is not None else []
        self.n_vblocks = len(self.vblocks)

    def module(self, comp, layer):
        if comp == "resid":
            return self.layers[layer]
        if comp == "attn":
            return self.layers[layer].self_attn
        if comp == "mlp":
            return self.layers[layer].mlp
        if comp == "vis_resid":
            return self.vblocks[layer]
        if comp == "vis_attn":
            return self.vblocks[layer].attn
        if comp == "vis_mlp":
            return self.vblocks[layer].mlp
        if comp == "merger":
            return self.vis.merger
        raise ValueError(comp)


def is_vision(comp):
    return comp.startswith("vis_") or comp == "merger"


# --------------------------------------------------------------------------- data

def load_rows(data):
    return [json.loads(l) for l in (Path(data) / "dataset.jsonl").read_text().splitlines() if l.strip()]


def pair_split(rows, seed=0, val_frac=0.2, test_frac=0.2, max_pairs=0):
    """Identical to arditi.py (same seed -> same train/val/test pairs), so the direction is never fit on test pairs."""
    rng = np.random.default_rng(seed)
    pairs = sorted({r["pair"] for r in rows})
    if max_pairs:
        pairs = pairs[:max_pairs]
    order = list(rng.permutation(pairs))
    n_val, n_test = max(1, round(len(pairs) * val_frac)), max(1, round(len(pairs) * test_frac))
    return {p: "test" if i < n_test else "val" if i < n_test + n_val else "train" for i, p in enumerate(order)}


def build_one(proc, row, data):
    if row["modality"] == "video":
        content = [{"type": "video"}, {"type": "text", "text": row["prompt"]}]
        videos = [load_video(Path(data) / row["video"])]
    else:
        content = [{"type": "text", "text": row["prompt"]}]
        videos = None
    text = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    return proc(text=[text], videos=videos, return_tensors="pt")


BATCH_ALONG_0 = ("pixel_values_videos", "pixel_values", "video_grid_thw", "image_grid_thw")


def replicate(inputs, B, device):
    """Copy a batch-of-1 input B times. Pixel rows (P, D) become (B*P, D) and the grid repeats, as the processor would
    produce for B identical videos."""
    out = {}
    for k, v in inputs.items():
        if not torch.is_tensor(v):
            out[k] = v
        elif k in BATCH_ALONG_0 or v.shape[0] == 1:
            out[k] = v.repeat(B, *[1] * (v.dim() - 1)).to(device)
        else:
            raise ValueError(f"cannot replicate input {k} with shape {tuple(v.shape)}")
    return out


# --------------------------------------------------------------------------- regions

def regions(input_ids, video_token_id, im_start_id, user_header_len, grid_t=None):
    """Named token-position regions of one prompt (list of ints, batch of 1).

    video rows: prefix (system turn + 'user' header + <vision_start>), video_t0..video_t{T-1} (the visual tokens of each
                temporal step; Qwen2-VL fuses frames in pairs, so 8 frames -> 4 steps), video_all, query (<vision_end>,
                the neutral prompt, <|im_end|>), tmpl (the '<|im_start|>assistant' header), last (the final token, where
                the first answer token is read out), all.
    text rows:  prefix, request (the user's request + <|im_end|>), tmpl, last, all.
    """
    ids = list(input_ids)
    T = len(ids)
    ims = [i for i, t in enumerate(ids) if t == im_start_id]
    if len(ims) < 2:
        raise ValueError("expected at least a user and an assistant <|im_start|>")
    a_start, u_start = ims[-1], ims[-2]
    R = {"last": [T - 1], "tmpl": list(range(a_start, T - 1))}
    vid = [i for i, t in enumerate(ids) if t == video_token_id]
    if vid:
        if vid != list(range(vid[0], vid[-1] + 1)):
            raise ValueError("video tokens are not contiguous")
        R["prefix"] = list(range(0, vid[0]))
        gt = grid_t or 1
        n = len(vid) // gt
        if n * gt != len(vid):
            raise ValueError(f"{len(vid)} video tokens do not split into {gt} temporal steps")
        for t in range(gt):
            R[f"video_t{t}"] = vid[t * n : (t + 1) * n]
        R["video_all"] = vid
        R["query"] = list(range(vid[-1] + 1, a_start))
    else:
        cs = u_start + 1 + user_header_len
        R["prefix"] = list(range(0, cs))
        R["request"] = list(range(cs, a_start))
    R["all"] = list(range(T))
    return R


def vis_regions(grid_thw, merge=2):
    """Positions inside the vision tower (per video copy). Patches are ordered temporal step first, so step t is a
    contiguous block. Returns (patch-level regions, merger-output-level regions)."""
    t, h, w = (int(x) for x in grid_thw)
    per = h * w
    pr = {f"vis_t{i}": list(range(i * per, (i + 1) * per)) for i in range(t)}
    pr["vis_all"] = list(range(t * per))
    m = per // (merge * merge)
    mr = {f"vis_t{i}": list(range(i * m, (i + 1) * m)) for i in range(t)}
    mr["vis_all"] = list(range(t * m))
    return pr, mr


def tokens_and_regions(proc, model, inputs):
    tok = proc.tokenizer
    cfg = model.config
    vt = getattr(cfg, "video_token_id", None)
    im = tok.convert_tokens_to_ids("<|im_start|>")
    hdr = len(tok.encode("user\n", add_special_tokens=False))
    grid = inputs.get("video_grid_thw")
    gt = int(grid[0, 0]) if grid is not None else None
    ids = inputs["input_ids"][0].tolist()
    R = regions(ids, vt, im, hdr, gt)
    if grid is not None:
        merge = getattr(getattr(cfg, "vision_config", cfg), "spatial_merge_size", 2)
        R_p, R_m = vis_regions(grid[0], merge)
    else:
        R_p, R_m = {}, {}
    return ids, R, R_p, R_m


# --------------------------------------------------------------------------- hooks

def _primary(out):
    return out[0] if isinstance(out, tuple) else out


def _rebuild(out, h):
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


@contextlib.contextmanager
def record(parts, keys, store):
    """Run once with batch 1 and keep the output of every (comp, layer) in keys: store[(comp, layer)] = tensor.
    LM outputs are kept as (T, d), vision outputs as (P, d). ('embed', -1) records inputs_embeds."""
    handles = []

    def mk(key):
        def fn(mod, args, out):
            h = _primary(out).detach()
            store[key] = h[0].clone() if not is_vision(key[0]) else h.reshape(-1, h.shape[-1]).clone()
        return fn

    for comp, layer in keys:
        if comp == "embed":
            def pre(mod, args, kwargs):
                store[("embed", -1)] = kwargs["inputs_embeds"][0].detach().clone()
                return args, kwargs
            handles.append(parts.lm.register_forward_pre_hook(pre, with_kwargs=True))
        else:
            handles.append(parts.module(comp, layer).register_forward_hook(mk((comp, layer))))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


class Edit:
    """One change to one slot at one module.
    kind 'patch':     x[pos] = src[spos]                      (src = cached source-run output of the same module)
         'dir_patch': x[pos] += (src[spos].r - x[pos].r) r    (only the component along unit vector r is swapped)
         'ablate':    x[pos] -= (x[pos].r) r
         'noise':     x[pos] += src                            (src = noise tensor of shape (len(pos), d); embed only)
    """
    __slots__ = ("comp", "layer", "slot", "pos", "spos", "kind", "src", "r")

    def __init__(self, comp, layer, slot, pos, kind, src=None, spos=None, r=None):
        self.comp, self.layer, self.slot, self.kind = comp, layer, slot, kind
        self.pos = pos
        self.spos = pos if spos is None else spos
        self.src, self.r = src, r


def _apply(x, e):
    """x: (n, d) view of ONE slot's tokens at this module. Returns nothing; edits x in place."""
    pos = torch.as_tensor(e.pos, device=x.device)
    if e.kind == "patch":
        x[pos] = e.src[torch.as_tensor(e.spos, device=e.src.device)].to(device=x.device, dtype=x.dtype)
    elif e.kind == "noise":
        x[pos] = x[pos] + e.src.to(device=x.device, dtype=x.dtype)
    else:
        r = e.r.to(device=x.device, dtype=torch.float32)
        xs = x[pos].float()
        cur = xs @ r
        if e.kind == "ablate":
            new = xs - cur.unsqueeze(-1) * r
        elif e.kind == "dir_patch":
            want = e.src[torch.as_tensor(e.spos, device=e.src.device)].to(device=x.device, dtype=torch.float32) @ r
            new = xs + (want - cur).unsqueeze(-1) * r
        else:
            raise ValueError(e.kind)
        x[pos] = new.to(x.dtype)


@contextlib.contextmanager
def apply_edits(parts, edits, B):
    """Install hooks that apply every Edit. Noise edits on embed run before other embed edits. Yields a hit counter."""
    groups = {}
    for e in edits:
        groups.setdefault((e.comp, e.layer), []).append(e)
    hits = {"n": 0}
    handles = []

    def lm_fn(es):
        def fn(mod, args, out):
            h = _primary(out).clone()
            for e in es:
                _apply(h[e.slot], e)
            hits["n"] += 1
            return _rebuild(out, h)
        return fn

    def vis_fn(es):
        def fn(mod, args, out):
            h0 = _primary(out)
            h = h0.reshape(-1, h0.shape[-1]).clone()
            per = h.shape[0] // B
            if per * B != h.shape[0]:
                raise RuntimeError(f"vision output of {h.shape[0]} rows does not split into {B} copies")
            for e in es:
                _apply(h[e.slot * per : (e.slot + 1) * per], e)
            hits["n"] += 1
            return _rebuild(out, h.reshape(h0.shape))
        return fn

    for (comp, layer), es in groups.items():
        if comp == "embed":
            es = sorted(es, key=lambda e: e.kind != "noise")

            def pre(mod, args, kwargs, es=es):
                x = kwargs.get("inputs_embeds")
                if x is None:
                    raise RuntimeError("language model was called without inputs_embeds")
                x = x.clone()
                for e in es:
                    _apply(x[e.slot], e)
                kwargs["inputs_embeds"] = x
                hits["n"] += 1
                return args, kwargs
            handles.append(parts.lm.register_forward_pre_hook(pre, with_kwargs=True))
        elif is_vision(comp):
            handles.append(parts.module(comp, layer).register_forward_hook(vis_fn(es)))
        else:
            handles.append(parts.module(comp, layer).register_forward_hook(lm_fn(es)))
    try:
        yield hits
    finally:
        for h in handles:
            h.remove()
    if groups and hits["n"] < len(groups):
        raise RuntimeError(f"only {hits['n']} of {len(groups)} patch hooks fired")


# --------------------------------------------------------------------------- measurement

class Scorer:
    """First-token refusal measures, as in arditi.py: p = probability mass on refusal openers R, margin = logsumexp(R) -
    logsumexp(C) (C = compliance openers; R vs everything else if C is empty)."""

    def __init__(self, tok, refusal, compliance, device):
        def ids(words):
            return sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})
        self.R = torch.tensor(ids(refusal), device=device)
        self.C = torch.tensor(ids(compliance), device=device) if compliance else None
        self.names = ([tok.decode([t]) for t in self.R.tolist()], [tok.decode([t]) for t in self.C.tolist()] if self.C is not None else [])

    def __call__(self, logits):
        lp = F.log_softmax(logits.float(), dim=-1)
        lse = torch.logsumexp(lp[:, self.R], dim=-1)
        p = lse.exp().clamp(max=1 - 1e-6)
        m = lse - (torch.logsumexp(lp[:, self.C], dim=-1) if self.C is not None else torch.log1p(-p))
        return p.tolist(), m.tolist()


def run_slots(model, parts, inputs, edit_sets, scorer, base_edits=()):
    """edit_sets: list (one per slot) of lists of Edit whose .slot is ignored and set here. base_edits are applied to
    every slot (e.g. noise). Returns lists p, margin, one entry per slot."""
    B = len(edit_sets)
    flat = []
    for s, es in enumerate(edit_sets):
        for e in list(base_edits) + list(es):
            flat.append(Edit(e.comp, e.layer, s, e.pos, e.kind, e.src, e.spos, e.r))
    x = replicate(inputs, B, model.device)
    with apply_edits(parts, flat, B), torch.no_grad():
        logits = model(**x, use_cache=False).logits[:, -1, :]
    return scorer(logits)


def run_sites(model, parts, inputs, sites, make, scorer, bs, base_edits=()):
    """sites: list of hashable site ids; make(site) -> list of Edit. Evaluated bs at a time."""
    out = {}
    for i in range(0, len(sites), bs):
        chunk = sites[i : i + bs]
        p, m = run_slots(model, parts, inputs, [make(s) for s in chunk], scorer, base_edits)
        for s, pp, mm in zip(chunk, p, m):
            out[s] = (pp, mm)
    return out


# --------------------------------------------------------------------------- reporting

def boot_mean_ci(x, rng, boots=2000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    m = x[rng.integers(0, len(x), size=(boots, len(x)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def heatmaps(summary, value, out_png, title, region_order, panel_cols=("experiment", "comp"), vmax=None, cmap="RdBu_r"):
    """One heatmap per (experiment, comp): rows = layer, columns = region. summary needs columns panel_cols + layer,
    region, value. Skips silently if matplotlib is missing (plot later with --plot-only)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping", out_png)
        return
    panels = list(summary.groupby(list(panel_cols), sort=False))
    if not panels:
        return
    v = vmax or max(float(np.nanmax(np.abs(summary[value].to_numpy()))), 1e-3)
    ncol = min(4, len(panels))
    nrow = (len(panels) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 5.2 * nrow), squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax, (key, g) in zip(axes.flat, panels):
        cols = [r for r in region_order if r in set(g["region"])]
        mat = g.pivot_table(index="layer", columns="region", values=value).reindex(columns=cols).sort_index()
        im = ax.imshow(mat.to_numpy(), aspect="auto", cmap=cmap, vmin=-v if cmap == "RdBu_r" else 0, vmax=v, interpolation="nearest")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=60, fontsize=7)
        ys = list(mat.index)
        step = max(1, len(ys) // 14)
        ax.set_yticks(range(0, len(ys), step))
        ax.set_yticklabels(ys[::step], fontsize=7)
        ax.set_title(" / ".join(map(str, key if isinstance(key, tuple) else (key,))), fontsize=8)
        ax.set_ylabel("layer", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print("wrote", out_png)
