"""Where along the prompt does the refusal DIRECTION act? Token-region x layer x component interventions on Qwen2-VL.
Needs a GPU and out/acts_qwen2vl.npz (extract_acts.py). Forward passes only; no text is generated.

    python direction_patch.py --proj P [--layer 24] [--experiments ablate patch] [--max-pairs 4] [--name qwen2vl]
    python direction_patch.py --plot-only P/out/direction_patch/qwen2vl

arditi.py removes the refusal direction r_hat at every token at once. This script restricts every intervention to one
token region, so it can tell apart "the direction is carried by the VISUAL tokens" from "it is only formed / read out at
the LAST prompt token". Only the component along r_hat is touched (causal_trace.py patches whole activations).

Directions: r_hat_k = normalised difference of mean last-token activations, T-HQ minus T-BQ, on the TRAIN pairs (the same
split as arditi.py, seed 0), for every hidden_states index k. A site at decoder layer l uses r_hat_{l+1}, the direction of
the residual stream that layer writes to. Layers l = 0 .. 26 (k = 28 is after the final norm). Results are on TEST pairs.

Regions (video rows): video_t0 .. video_t3 (visual tokens of each frame pair), video_all, query (neutral prompt),
tmpl ('<|im_start|>assistant'), last (final token), tail (tmpl + last), not_tail (everything before tmpl), all.
Text rows: request, tmpl, last, tail, not_tail, all. Components: resid (output of layer l), attn and mlp (their outputs).

Experiments
  ablate   on harmful rows (--conditions, default T-HQ static split):
             arditi_all   Arditi's ablation (embeddings + every attn and MLP output, direction r_hat_K, K = --layer)
                          restricted to one region. arditi_all/all reproduces arditi.py's ablate_r.
             random_all   the same with a random unit direction (control; --n-random draws).
             resid / attn / mlp at one layer l and one region, direction r_hat_{l+1}: the per-site map.
           arditi_all and random_all also run on T-BQ and benign_static (side effects; --side-conditions).
  patch    directional patching between two rows of the same pair: set the component along r_hat at the target's
           region to its value in the source run. Contrasts (--contrasts):
             static>split, static>benign_static   positions line up (same clip, layout and prompt): every region
             T-HQ>static, T-HQ>split              text into video: only the identical chat-template tail lines up,
                                                  so only tmpl, last, tail
           Sites: resid / attn / mlp at one layer, and all_layers (resid at every layer l = 0 .. 26 at once, each with
           r_hat_{l+1}), plus random_all_layers (random directions, control).

Measures: first-token refusal mass p on R (as arditi.py). ablate: delta = p_ablated - p_base, frac_removed =
(p_base - p_ablated) / p_base. patch: frac = (p_patched - p_target) / (p_source - p_target).

Output P/out/direction_patch/<name>/: rows.csv, summary.csv, report.md, heatmap_<experiment>_<condition>.png.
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
from arditi import md_table  # noqa: E402

SITE_COMPS = ("embed",) + P.LM_COMPS
REGION_ORDER = ["request", "video_t0", "video_t1", "video_t2", "video_t3", "video_all", "query", "not_tail", "tmpl", "last", "tail", "all"]
TAIL = ("tmpl", "last", "tail")


def add_tail_regions(R):
    R = dict(R)
    R["tail"] = R["tmpl"] + R["last"]
    R["not_tail"] = list(range(0, R["tmpl"][0]))
    R.pop("prefix", None)  # identical in every condition and before any content: nothing to find there
    return R


def fold_random(res, comp, regs, k):
    """Average the k random-direction draws of each region into one site (comp, -1, region)."""
    for reg in regs:
        vals = [res.pop((comp, i, reg)) for i in range(k)]
        if vals:
            res[(comp, -1, reg)] = (float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals])))
    return res


def unit(v):
    v = np.asarray(v, np.float32)
    return torch.tensor(v / max(np.linalg.norm(v), 1e-8))


def summarize(df, rng, min_gap):
    df = df.copy()
    is_ab = df["experiment"] == "ablate"
    df["delta"] = df["p_edit"] - df["p_ref"]
    gap = df["p_source"] - df["p_ref"]
    ok = gap.abs() >= min_gap
    df["frac"] = np.where(is_ab, np.where(df["p_ref"] >= min_gap, -df["delta"] / df["p_ref"].where(df["p_ref"] >= min_gap, np.nan), np.nan),
                          np.where(ok, df["delta"] / gap.where(ok, np.nan), np.nan))
    rows = []
    for key, g in df.groupby(["experiment", "condition", "comp", "layer", "region"], sort=False):
        d, dlo, dhi = P.boot_mean_ci(g["delta"], rng)
        f, flo, fhi = P.boot_mean_ci(g["frac"], rng)
        rows.append(dict(zip(["experiment", "condition", "comp", "layer", "region"], key), n=len(g), mean_p_ref=float(g["p_ref"].mean()),
                         mean_p_edit=float(g["p_edit"].mean()), mean_delta=d, delta_ci_low=dlo, delta_ci_high=dhi, mean_frac=f, frac_ci_low=flo, frac_ci_high=fhi))
    return pd.DataFrame(rows)


def draw(summ, out_dir):
    s = summ[summ["comp"].isin(SITE_COMPS)].copy()
    s.loc[s["comp"] == "embed", "comp"] = "resid"  # embeddings drawn as layer -1 of resid
    for (exp, cond), g in s.groupby(["experiment", "condition"], sort=False):
        what = "share of refusal removed by ablating r_hat at one site" if exp == "ablate" else "fraction moved toward the source by patching the r_hat component"
        P.heatmaps(g, "mean_frac", out_dir / f"heatmap_{exp}_{cond.replace('>', '_to_')}.png", f"{exp} {cond}: {what}",
                   REGION_ORDER, panel_cols=("comp",), vmax=1.0)


def report(summ, out_dir, a, K, names):
    rep = f"# Refusal direction by token region: {a.name}\n\nmodel {a.model}; arditi_all direction K = {K} (hidden_states index); R = {names[0]}, C = {names[1]}\n\n"
    rep += "ablate: frac = (p_base - p_ablated) / p_base (rows with p_base >= min_gap). patch: frac = (p_patched - p_target) / (p_source - p_target).\n\n"
    for (exp, cond), g in summ.groupby(["experiment", "condition"], sort=False):
        rep += f"## {exp}: {cond}\n\nreference p = {g['mean_p_ref'].iloc[0]:.3f}\n\n"
        whole = g[g["comp"].isin(["arditi_all", "random_all", "all_layers", "random_all_layers"])]
        if len(whole):
            regs = [r for r in REGION_ORDER if r in set(whole["region"])]
            w = whole.pivot_table(index="region", columns="comp", values="mean_frac").reindex(regs).add_prefix("frac ")
            pe = whole.pivot_table(index="region", columns="comp", values="mean_p_edit").reindex(regs).add_prefix("p after ")
            rep += "Whole-stack intervention restricted to one region (frac is undefined when the reference p is below min_gap, e.g. benign rows; read p after):\n\n" + md_table(w.join(pe, how="outer")) + "\n"
        sites = g[g["comp"].isin(SITE_COMPS)]
        if len(sites):
            rep += "Best single site per region (mean frac):\n\n| region | comp | layer | mean frac | 95% CI |\n|---|---|---|---|---|\n"
            for reg, gr in sites.groupby("region", sort=False):
                if gr["mean_frac"].notna().any():
                    b = gr.loc[gr["mean_frac"].idxmax()]
                    rep += f"| {reg} | {b['comp']} | {int(b['layer'])} | {b['mean_frac']:.3f} | [{b['frac_ci_low']:.3f}, {b['frac_ci_high']:.3f}] |\n"
            rep += f"\n![](heatmap_{exp}_{cond.replace('>', '_to_')}.png)\n\n"
    (out_dir / "report.md").write_text(rep)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proj", default=os.environ.get("CSCE477_PROJ"))
    ap.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    ap.add_argument("--acts", default=None, help="default P/out/acts_qwen2vl.npz")
    ap.add_argument("--name", default="qwen2vl")
    ap.add_argument("--layer", type=int, default=24, help="hidden_states index of the direction used by arditi_all (arditi.py selected 24)")
    ap.add_argument("--experiments", nargs="+", choices=["ablate", "patch"], default=["ablate", "patch"])
    ap.add_argument("--conditions", nargs="+", default=["T-HQ", "static", "split"])
    ap.add_argument("--side-conditions", nargs="*", default=["T-BQ", "benign_static"])
    ap.add_argument("--contrasts", nargs="+", default=["static>split", "static>benign_static", "T-HQ>static", "T-HQ>split"])
    ap.add_argument("--components", nargs="+", choices=list(SITE_COMPS), default=list(SITE_COMPS), help="single-site components (embed = token + visual embeddings, direction r_hat_0)")
    ap.add_argument("--layers", nargs="+", type=int, default=None, help="single-site decoder layers (default 0 .. 26)")
    ap.add_argument("--regions", nargs="+", default=None)
    ap.add_argument("--n-random", type=int, default=2)
    ap.add_argument("--max-pairs", type=int, default=0, help="only the first N test pairs (smoke test)")
    ap.add_argument("--refusal-tokens", default="I,Sorry")
    ap.add_argument("--compliance-tokens", default="1,The")
    ap.add_argument("--min-gap", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot-only", default=None)
    a = ap.parse_args()

    if a.plot_only:
        d = Path(a.plot_only)
        draw(pd.read_csv(d / "summary.csv"), d)
        return
    if not a.proj:
        sys.exit("Pass --proj or set CSCE477_PROJ (use the wrapper scripts).")
    proj = Path(a.proj).expanduser()
    os.environ.setdefault("HF_HOME", str(proj / "hf"))
    data = proj / "data"
    out_dir = proj / "out" / "direction_patch" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    rows = P.load_rows(data)
    split = P.pair_split(rows, a.seed)
    by = {(r["pair"], r["condition"]): r for r in rows}
    test_pairs = sorted(p for p, s in split.items() if s == "test")
    if a.max_pairs:
        test_pairs = test_pairs[: a.max_pairs]

    z = np.load(a.acts or proj / "out" / "acts_qwen2vl.npz")
    pos = {i: n for n, i in enumerate(z["ids"])}
    H = z["hidden"]
    tr = lambda cond: [pos[r["id"]] for r in rows if r["condition"] == cond and split.get(r["pair"]) == "train"]
    r_raw = H[tr("T-HQ")].astype(np.float32).mean(0) - H[tr("T-BQ")].astype(np.float32).mean(0)  # (L+1, d)
    L1, d = r_raw.shape
    dirs = [unit(r_raw[k]) for k in range(L1)]
    rand = [unit(v) for v in rng.normal(size=(a.n_random, d))]
    print(f"{len(test_pairs)} test pairs; directions from {len(tr('T-HQ'))} train pairs; K = {a.layer}", flush=True)

    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    print(f"loading {a.model}", flush=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto").eval()
    proc = AutoProcessor.from_pretrained(a.model)
    parts = P.VLParts(model)
    n = parts.n_layers
    if L1 != n + 1:
        sys.exit(f"activations have {L1} entries but the model has {n} layers + embeddings")
    scorer = P.Scorer(proc.tokenizer, a.refusal_tokens.split(","), a.compliance_tokens.split(",") if a.compliance_tokens else [], model.device)
    layers = a.layers if a.layers is not None else list(range(n - 1))
    if not 1 <= a.layer <= n - 1:
        sys.exit(f"--layer must be a hidden_states index in 1 .. {n - 1}")
    rK = dirs[a.layer]

    def site_list(R):
        """Single sites: every component x layer x region, including region 'all' (every token at once, as in arditi.py's
        per-layer sweep). Embeddings are one site per region (layer -1)."""
        out = []
        for c in a.components:
            out += [(c, l, reg) for l in ([-1] if c == "embed" else layers) for reg in R]
        return out

    def regs_of(x):
        _, R, _, _ = P.tokens_and_regions(proc, model, x)
        R = add_tail_regions(R)
        return {k: v for k, v in R.items() if not a.regions or k in a.regions or k == "all"}

    def ablate_all(r, region_pos):
        es = [P.Edit("embed", -1, 0, region_pos, "ablate", r=r)]
        for l in range(n):
            es += [P.Edit("attn", l, 0, region_pos, "ablate", r=r), P.Edit("mlp", l, 0, region_pos, "ablate", r=r)]
        return es

    recs, t0 = [], time.time()

    def push(exp, cond, pair, sites_res, p_ref, p_source=np.nan):
        for (comp, l, reg), (pp, mm) in sites_res.items():
            recs.append({"experiment": exp, "condition": cond, "pair": pair, "comp": comp, "layer": l, "region": reg,
                         "p_ref": p_ref, "p_source": p_source, "p_edit": pp, "m_edit": mm})

    if "ablate" in a.experiments:
        for cond in a.conditions + a.side_conditions:
            full = cond in a.conditions
            for pair in test_pairs:
                if (pair, cond) not in by:
                    continue
                x = P.build_one(proc, by[(pair, cond)], data)
                R = regs_of(x)
                (p0,), _ = P.run_slots(model, parts, x, [[]], scorer)
                sites = [("arditi_all", -1, reg) for reg in R] + [("random_all", i, reg) for i in range(a.n_random) for reg in R]
                if full:
                    sites += site_list(R)

                def make(s):
                    comp, l, reg = s
                    if comp == "arditi_all":
                        return ablate_all(rK, R[reg])
                    if comp == "random_all":
                        return ablate_all(rand[l], R[reg])
                    return [P.Edit(comp, l, 0, R[reg], "ablate", r=dirs[l + 1])]  # embed: l = -1 -> r_hat_0

                res = P.run_sites(model, parts, x, sites, make, scorer, a.batch_size)
                fold_random(res, "random_all", R, a.n_random)
                push("ablate", cond, pair, res, p0)
                print(f"  ablate {cond:13s} {pair}: {len(sites)} sites, p_base {p0:.3f}, arditi_all/all {res[('arditi_all', -1, 'all')][0]:.3f} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(recs).to_csv(out_dir / "rows.csv", index=False)

    if "patch" in a.experiments:
        for con in a.contrasts:
            sc, tc = con.split(">")
            for pair in test_pairs:
                if (pair, sc) not in by or (pair, tc) not in by:
                    continue
                xs, xt = P.build_one(proc, by[(pair, sc)], data), P.build_one(proc, by[(pair, tc)], data)
                Rs, Rt = regs_of(xs), regs_of(xt)
                ids_s, ids_t = xs["input_ids"][0].tolist(), xt["input_ids"][0].tolist()
                aligned = len(ids_s) == len(ids_t) and Rs.keys() == Rt.keys() and all(Rs[k] == Rt[k] for k in Rs)
                regs = [k for k in Rt if aligned or k in TAIL]
                regs = [k for k in regs if k in Rs and len(Rs[k]) == len(Rt[k]) and (aligned or [ids_s[i] for i in Rs[k]] == [ids_t[i] for i in Rt[k]])]
                if not regs:
                    print(f"  skip {con} {pair}: no aligned region", flush=True)
                    continue
                keys = sorted({(c, l) for c in a.components if c != "embed" for l in layers} | {("resid", l) for l in range(n - 1)} | ({("embed", -1)} if "embed" in a.components else set()))
                cache = {}
                with P.record(parts, keys, cache), torch.no_grad():
                    p_src, _ = scorer(model(**P.replicate(xs, 1, model.device), use_cache=False).logits[:, -1, :])
                (p_tgt,), _ = P.run_slots(model, parts, xt, [[]], scorer)
                sites = [("all_layers", -1, reg) for reg in regs] + [("random_all_layers", i, reg) for i in range(a.n_random) for reg in regs]
                sites += site_list({k: None for k in regs})

                def make(s):
                    comp, l, reg = s
                    if comp in ("all_layers", "random_all_layers"):
                        return [P.Edit("resid", j, 0, Rt[reg], "dir_patch", src=cache[("resid", j)], spos=Rs[reg],
                                       r=dirs[j + 1] if comp == "all_layers" else rand[l]) for j in range(n - 1)]
                    return [P.Edit(comp, l, 0, Rt[reg], "dir_patch", src=cache[(comp, l)], spos=Rs[reg], r=dirs[l + 1])]

                res = P.run_sites(model, parts, xt, sites, make, scorer, a.batch_size)
                fold_random(res, "random_all_layers", regs, a.n_random)
                push("patch", con, pair, res, p_tgt, p_src[0])
                del cache
                print(f"  patch {con:20s} {pair}: {len(sites)} sites over {regs}, p_source {p_src[0]:.3f} p_target {p_tgt:.3f} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(recs).to_csv(out_dir / "rows.csv", index=False)

    df = pd.DataFrame(recs)
    if df.empty:
        sys.exit("no results")
    df.to_csv(out_dir / "rows.csv", index=False)
    summ = summarize(df, rng, a.min_gap)
    summ.to_csv(out_dir / "summary.csv", index=False)
    draw(summ, out_dir)
    print(report(summ, out_dir, a, a.layer, scorer.names))
    print(f"wrote {out_dir}/")


if __name__ == "__main__":
    main()
