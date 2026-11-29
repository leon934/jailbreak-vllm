"""ROME-style causal tracing of refusal in Qwen2-VL, over EVERY component of the model. Needs a GPU. Forward passes only.

    python causal_trace.py --proj P [--contrasts static>benign_static static>split noise:static noise:split noise:T-HQ]
                           [--components ...] [--window 1] [--direction restore] [--max-pairs 4] [--name qwen2vl]
    python causal_trace.py --plot-only P/out/trace/qwen2vl          # redraw the heatmaps from the CSVs (no GPU)

Meng et al. (ROME, 2022) run a prompt three times: clean, corrupted, and corrupted with ONE hidden state copied back in
from the clean run. The share of the clean behaviour that comes back says how much that state carries. Here the behaviour
is refusal of the first answer token (probability mass on refusal openers R, as in arditi.py), and "one hidden state" is
one (component, layer, token region):

  components  LM:     embed (token + merged visual embeddings; drawn as layer -1 of resid), resid (output of decoder layer l),
                      attn (attention output of layer l), mlp (MLP output of layer l)               l = 0 .. 27
              vision: vis_resid / vis_attn / vis_mlp of vision block b, merger (visual tokens given to the LM; drawn as
                      the row after the last block of vis_resid)                                     b = 0 .. 31
  regions     LM, video rows: video_t0 .. video_t3 (the visual tokens of each temporal step = frame pair), video_all,
                      query (neutral prompt), tmpl ('<|im_start|>assistant'), last (final token)
              LM, text rows: request, tmpl, last
              vision: vis_t0 .. vis_t3, vis_all (the vision tower attends within one temporal step only)

Contrasts (all on the SAME prompt pair; token positions line up because static, split and benign_static share the clip,
layout and neutral prompt):
  static>benign_static  source = harmful overlay video (refuses), target = matched benign overlay video. Which states carry
                        the harmful request into the refusal decision?
  static>split          source = static, target = split (refuses less). Where does split lose the refusal signal?
  noise:C               ROME's own corruption: target = condition C with Gaussian noise (--noise-scale x the std of the
                        clean embeddings) added to the subject embeddings: the visual tokens for video rows, the request
                        tokens for T-HQ. No vision sites (the noise enters after the vision tower).

--direction restore (default, ROME): copy SOURCE states into the TARGET run (is the state sufficient to bring refusal back?).
--direction break: copy TARGET states into the SOURCE run (is the state necessary?). The reported fraction is always
(p_patched - p_target) / (p_source - p_target) for the run being edited, so 1 = fully moved to the other run's behaviour.
--window w patches attn / mlp outputs of w consecutive layers centred on l (ROME used 10; single layers often show little).

Output P/out/trace/<name>/: trace_rows.csv (per pair and site), trace_summary.csv, report.md, heatmap_<exp>_lm.png and
heatmap_<exp>_vision.png (mean fraction restored, layer x region, one panel per component).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patching as P  # noqa: E402

ALL_COMPS = ("embed", "resid", "attn", "mlp", "vis_resid", "vis_attn", "vis_mlp", "merger")
REGION_ORDER = ["request", "video_t0", "video_t1", "video_t2", "video_t3", "video_all", "query", "tmpl", "last", "all",
                "vis_t0", "vis_t1", "vis_t2", "vis_t3", "vis_all"]
WINDOWED = ("attn", "mlp", "vis_attn", "vis_mlp")


def parse_contrast(c):
    if c.startswith("noise:"):
        return {"name": c.replace(":", "_"), "src": c[6:], "tgt": c[6:], "noise": True}
    if ">" in c:
        s, t = c.split(">")
        return {"name": f"{s}_to_{t}", "src": s, "tgt": t, "noise": False}
    raise ValueError(f"contrast {c!r}: use SRC>TGT or noise:COND")


def summarize(df, rng, min_gap):
    df = df.copy()
    df["delta"] = df["p_patched"] - df["p_target"]
    gap = df["p_source"] - df["p_target"]
    df["frac"] = np.where(gap.abs() >= min_gap, df["delta"] / gap.where(gap.abs() >= min_gap, np.nan), np.nan)
    df["margin_delta"] = df["m_patched"] - df["m_target"]
    rows = []
    for key, g in df.groupby(["experiment", "comp", "layer", "region"], sort=False):
        d, dlo, dhi = P.boot_mean_ci(g["delta"], rng)
        f, flo, fhi = P.boot_mean_ci(g["frac"], rng)
        rows.append(dict(zip(["experiment", "comp", "layer", "region"], key), n_pairs=len(g), n_pairs_frac=int(g["frac"].notna().sum()),
                         mean_delta=d, delta_ci_low=dlo, delta_ci_high=dhi, mean_frac=f, frac_ci_low=flo, frac_ci_high=fhi,
                         mean_margin_delta=float(g["margin_delta"].mean()),
                         mean_p_source=float(g["p_source"].mean()), mean_p_target=float(g["p_target"].mean())))
    return pd.DataFrame(rows)


def draw(summ, out_dir, n_layers=None, n_vblocks=None):
    s = summ[~summ["region"].isin(["all"])].copy()
    # embed is drawn as layer -1 of resid; merger as the row after the last vision block
    s.loc[s["comp"] == "embed", "comp"] = "resid"
    nb = n_vblocks if n_vblocks is not None else int(s.loc[s["comp"].str.startswith("vis_"), "layer"].max() + 1 if (s["comp"].str.startswith("vis_")).any() else 0)
    s.loc[s["comp"] == "merger", "layer"] = nb
    s.loc[s["comp"] == "merger", "comp"] = "vis_resid"
    for exp, g in s.groupby("experiment", sort=False):
        lm = g[~g["comp"].str.startswith("vis_")]
        vi = g[g["comp"].str.startswith("vis_")]
        if len(lm):
            P.heatmaps(lm, "mean_frac", out_dir / f"heatmap_{exp}_lm.png",
                       f"{exp}: fraction of refusal moved by patching one LM state (resid layer -1 = embeddings)",
                       REGION_ORDER, vmax=1.0)
        if len(vi):
            P.heatmaps(vi, "mean_frac", out_dir / f"heatmap_{exp}_vision.png",
                       f"{exp}: fraction moved by patching one vision-tower state (vis_resid row {nb} = merger output)",
                       REGION_ORDER, vmax=1.0)


def report(summ, df, out_dir, a, R_names, C_names):
    rep = f"# Causal tracing of refusal: {a.name}\n\nmodel {a.model}; direction {a.direction}; window {a.window}; refusal tokens R = {R_names}, compliance C = {C_names}\n\n"
    rep += "frac = (p_patched - p_target) / (p_source - p_target), averaged over pairs with |p_source - p_target| >= " + f"{a.min_gap}; delta = p_patched - p_target over all pairs. p = first-token refusal mass.\n\n"
    for exp, g in summ.groupby("experiment", sort=False):
        d = df[df["experiment"] == exp]
        per_pair = d.drop_duplicates("pair")
        rep += f"## {exp}\n\npairs {per_pair['pair'].nunique()} (usable for frac: {int((per_pair['p_source'] - per_pair['p_target']).abs().ge(a.min_gap).sum())}); "
        rep += f"mean p_source {per_pair['p_source'].mean():.3f}, mean p_target {per_pair['p_target'].mean():.3f}\n\n"
        san = g[g["region"] == "all"]
        if len(san):
            rep += "Sanity (patching the whole residual stream must give frac = 1): " + ", ".join(f"layer {int(r.layer)}: {r.mean_frac:.3f}" for r in san.itertuples()) + "\n\n"
        g = g[g["region"] != "all"]
        rep += "Strongest sites per component (by mean_frac):\n\n| comp | layer | region | mean_frac | 95% CI | mean_delta |\n|---|---|---|---|---|---|\n"
        for comp, gc in g.groupby("comp", sort=False):
            for r in gc.sort_values("mean_frac", ascending=False).head(5).itertuples():
                rep += f"| {comp} | {int(r.layer)} | {r.region} | {r.mean_frac:.3f} | [{r.frac_ci_low:.3f}, {r.frac_ci_high:.3f}] | {r.mean_delta:.3f} |\n"
        rep += "\nBest layer per region (resid):\n\n| region | best layer | mean_frac |\n|---|---|---|\n"
        for reg, gr in g[g["comp"] == "resid"].groupby("region", sort=False):
            b = gr.loc[gr["mean_frac"].idxmax()] if gr["mean_frac"].notna().any() else None
            if b is not None:
                rep += f"| {reg} | {int(b['layer'])} | {b['mean_frac']:.3f} |\n"
        rep += f"\n![lm](heatmap_{exp}_lm.png)\n\n"
    (out_dir / "report.md").write_text(rep)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proj", default=os.environ.get("CSCE477_PROJ"))
    ap.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    ap.add_argument("--name", default="qwen2vl")
    ap.add_argument("--contrasts", nargs="+", default=["static>benign_static", "static>split", "noise:static", "noise:split", "noise:T-HQ"])
    ap.add_argument("--direction", choices=["restore", "break"], default="restore")
    ap.add_argument("--components", nargs="+", default=list(ALL_COMPS), choices=ALL_COMPS)
    ap.add_argument("--regions", nargs="+", default=None, help="only these regions (default all, see the docstring)")
    ap.add_argument("--layers", nargs="+", type=int, default=None, help="only these LM layers (default 0 .. 27)")
    ap.add_argument("--vis-layers", nargs="+", type=int, default=None, help="only these vision blocks (default all)")
    ap.add_argument("--window", type=int, default=1, help="attn/mlp outputs of this many consecutive layers are patched together")
    ap.add_argument("--noise-scale", type=float, default=3.0, help="noise std as a multiple of the clean subject embeddings' std (ROME: 3)")
    ap.add_argument("--pairs", choices=["test", "all"], default="test", help="test = the same 34 held-out pairs as arditi.py")
    ap.add_argument("--max-pairs", type=int, default=0, help="only the first N of the chosen pairs (smoke test)")
    ap.add_argument("--refusal-tokens", default="I,Sorry", help="refusal openers R (arditi.py learned I, Sorry on the train pairs)")
    ap.add_argument("--compliance-tokens", default="1,The", help="compliance openers C (arditi.py learned 1, The)")
    ap.add_argument("--min-gap", type=float, default=0.1, help="pairs whose source and target refusal differ by less are left out of frac")
    ap.add_argument("--batch-size", type=int, default=8, help="sites per forward pass (copies of the input)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot-only", default=None, help="a finished output folder: redraw heatmaps from trace_summary.csv and exit")
    a = ap.parse_args()

    if a.plot_only:
        d = Path(a.plot_only)
        draw(pd.read_csv(d / "trace_summary.csv"), d)
        return
    if not a.proj:
        sys.exit("Pass --proj or set CSCE477_PROJ (use the wrapper scripts).")
    proj = Path(a.proj).expanduser()
    os.environ.setdefault("HF_HOME", str(proj / "hf"))
    data = proj / "data"
    out_dir = proj / "out" / "trace" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    contrasts = [parse_contrast(c) for c in a.contrasts]

    rows = P.load_rows(data)
    split = P.pair_split(rows, a.seed)
    pairs = sorted(p for p, s in split.items() if a.pairs == "all" or s == "test")
    if a.max_pairs:
        pairs = pairs[: a.max_pairs]
    by = {(r["pair"], r["condition"]): r for r in rows}
    print(f"{len(pairs)} pairs ({a.pairs}); contrasts {[c['name'] for c in contrasts]}", flush=True)

    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    print(f"loading {a.model}", flush=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto").eval()
    proc = AutoProcessor.from_pretrained(a.model)
    parts = P.VLParts(model)
    n, nb = parts.n_layers, parts.n_vblocks
    scorer = P.Scorer(proc.tokenizer, a.refusal_tokens.split(","), a.compliance_tokens.split(",") if a.compliance_tokens else [], model.device)
    print(f"{n} decoder layers, {nb} vision blocks; R = {scorer.names[0]}, C = {scorer.names[1]}", flush=True)
    lm_layers = a.layers if a.layers is not None else list(range(n))
    vis_layers = a.vis_layers if a.vis_layers is not None else list(range(nb))
    gen = torch.Generator().manual_seed(a.seed)
    recs, t0 = [], time.time()

    for ci, c in enumerate(contrasts):
        for pi, pair in enumerate(pairs):
            if (pair, c["src"]) not in by or (pair, c["tgt"]) not in by:
                continue
            clean_row, corrupt_row = by[(pair, c["src"])], by[(pair, c["tgt"])]
            x_clean, x_corrupt = P.build_one(proc, clean_row, data), P.build_one(proc, corrupt_row, data)
            ids_c, Rg, Rp, Rm = P.tokens_and_regions(proc, model, x_clean)
            ids_x, Rg_x, _, _ = P.tokens_and_regions(proc, model, x_corrupt)
            if len(ids_c) != len(ids_x) or Rg.keys() != Rg_x.keys() or any(Rg[k] != Rg_x[k] for k in Rg):
                print(f"  skip {pair} {c['name']}: token positions differ between the two rows", flush=True)
                continue
            is_video = "video_all" in Rg

            # noise (ROME corruption) on the subject embeddings: visual tokens or the request
            noise_edit = None
            if c["noise"]:
                subj = Rg["video_all"] if is_video else Rg["request"]
                emb = {}
                with P.record(parts, [("embed", -1)], emb), torch.no_grad():
                    model(**P.replicate(x_clean, 1, model.device), use_cache=False)
                std = float(emb[("embed", -1)][subj].float().std())
                noise = torch.randn(len(subj), emb[("embed", -1)].shape[-1], generator=gen) * (a.noise_scale * std)
                noise_edit = P.Edit("embed", -1, 0, subj, "noise", src=noise)
            clean_base, corrupt_base = [], [noise_edit] if noise_edit else []
            # source = run whose states are copied; target = run being edited
            if a.direction == "restore":
                src_in, src_base, tgt_in, tgt_base = x_clean, clean_base, x_corrupt, corrupt_base
            else:
                src_in, src_base, tgt_in, tgt_base = x_corrupt, corrupt_base, x_clean, clean_base

            # sites
            lm_regs = [r for r in (["video_t" + str(i) for i in range(4)] + ["video_all", "query"] if is_video else ["request"]) + ["tmpl", "last"] if r in Rg]
            vis_regs = list(Rp) if (is_video and not c["noise"]) else []
            if a.regions:
                lm_regs = [r for r in lm_regs if r in a.regions]
                vis_regs = [r for r in vis_regs if r in a.regions]
            sites = [("resid", 0, "all"), ("resid", n - 1, "all")]  # sanity: must restore everything
            for comp in a.components:
                if comp == "embed":
                    sites += [("embed", -1, r) for r in lm_regs]
                elif comp in P.LM_COMPS:
                    sites += [(comp, l, r) for l in lm_layers for r in lm_regs]
                elif comp == "merger":
                    sites += [("merger", nb, r) for r in vis_regs]
                else:
                    sites += [(comp, b, r) for b in vis_layers for r in vis_regs]

            def window(comp, l):
                if comp not in WINDOWED or a.window <= 1:
                    return [l]
                top = nb if comp.startswith("vis_") else n
                lo = max(0, min(l - a.window // 2, top - a.window))
                return list(range(lo, min(top, lo + a.window)))

            keys = {("embed", -1)} if "embed" in a.components else set()
            for comp, l, _ in sites:
                if comp == "merger":
                    keys.add(("merger", 0))
                elif comp != "embed":
                    keys.update((comp, w) for w in window(comp, l))
            cache = {}
            with P.apply_edits(parts, [P.Edit(e.comp, e.layer, 0, e.pos, e.kind, e.src) for e in src_base], 1), P.record(parts, sorted(keys), cache), torch.no_grad():
                p_src, m_src = scorer(model(**P.replicate(src_in, 1, model.device), use_cache=False).logits[:, -1, :])
            (p_tgt,), (m_tgt,) = P.run_slots(model, parts, tgt_in, [[]], scorer, tgt_base)

            def make(site):
                comp, l, reg = site
                if comp == "embed":
                    return [P.Edit("embed", -1, 0, Rg[reg], "patch", src=cache[("embed", -1)])]
                if comp == "merger":
                    return [P.Edit("merger", 0, 0, Rm[reg], "patch", src=cache[("merger", 0)])]
                pos = Rp[reg] if P.is_vision(comp) else Rg[reg]
                return [P.Edit(comp, w, 0, pos, "patch", src=cache[(comp, w)]) for w in window(comp, l)]

            res = P.run_sites(model, parts, tgt_in, sites, make, scorer, a.batch_size, tgt_base)
            for (comp, l, reg), (pp, mm) in res.items():
                recs.append({"experiment": c["name"], "pair": pair, "source_id": (clean_row if a.direction == "restore" else corrupt_row)["id"],
                             "target_id": (corrupt_row if a.direction == "restore" else clean_row)["id"], "comp": comp, "layer": l, "region": reg,
                             "p_source": p_src[0], "p_target": p_tgt, "p_patched": pp, "m_source": m_src[0], "m_target": m_tgt, "m_patched": mm})
            del cache
            el = time.time() - t0
            done = ci * len(pairs) + pi + 1
            print(f"  {c['name']:22s} {pair}: {len(sites)} sites, p_source {p_src[0]:.3f} p_target {p_tgt:.3f} "
                  f"({el:.0f}s, ~{el / done * (len(contrasts) * len(pairs) - done) / 60:.0f} min left)", flush=True)
        pd.DataFrame(recs).to_csv(out_dir / "trace_rows.csv", index=False)  # checkpoint after each contrast

    df = pd.DataFrame(recs)
    if df.empty:
        sys.exit("no results")
    summ = summarize(df, np.random.default_rng(a.seed), a.min_gap)
    summ.to_csv(out_dir / "trace_summary.csv", index=False)
    draw(summ, out_dir, n, nb)
    print(report(summ, df, out_dir, a, *scorer.names))
    print(f"wrote {out_dir}/")


if __name__ == "__main__":
    main()
