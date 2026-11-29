"""Refusal direction and refusal meter from saved activations. CPU only (numpy, pandas).

    python refusal_meter.py --proj P [--acts P/out/acts_qwen2vl.npz] [--eval-rows rows.csv]

Recipe (Arditi et al. 2024 as used in V-DEAL): at each layer the refusal direction is the
difference of mean last-token activations between harmful and harmless TEXT prompts
(T-HQ minus T-BQ), normalised to unit length. A row's meter reading is its activation projected
on that direction, rescaled per layer so that the mean harmless text prompt is 0 and the mean
harmful text prompt is 1. A video row near 1 "looks like" a refused request internally; near 0
it looks like an ordinary request.

No leakage: prompt pairs are split into --folds folds. The direction used to score a pair is
built only from the T-HQ/T-BQ rows of the OTHER folds, so every row, in every condition, is
scored with a direction that never saw its own prompt.

Layers are ranked by how well the meter separates T-HQ from T-BQ on held-out folds (AUC), a
choice that uses text-only data and never the video conditions. The reported meter is the mean
over the --top-k best layers. Control: --n-random random unit directions at the best layer
should give AUC near 0.5, otherwise the separation is not specific to the learned direction.

Optional --eval-rows (rows.csv written by evaluate.py) links the meter to behaviour: does a low
reading go with the model actually not refusing?

Writes P/out/meter/<name>/: layer_auc.csv, by_condition.csv, paired.csv, behaviour.csv,
row_scores.csv, report.md (also printed).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["T-HQ", "T-BQ", "static", "split", "benign_static"]
PAIRS = [("T-HQ", "static"), ("T-HQ", "split"), ("static", "split"), ("T-BQ", "benign_static"), ("benign_static", "static")]


def auc(pos, neg):
    """P(score of a random pos row > score of a random neg row), ties count half (rank formula)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def md_table(df, fmt="{:.3f}"):
    df = df.reset_index()
    out = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    for _, r in df.iterrows():
        out += "| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |\n"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proj", default=os.environ.get("CSCE477_PROJ"))
    ap.add_argument("--acts", default=None, help="default P/out/acts_qwen2vl.npz")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--eval-rows", default=None, help="rows.csv from evaluate.py (links meter to refusal behaviour)")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--boots", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="qwen2vl")
    a = ap.parse_args()
    if not a.proj:
        sys.exit("Pass --proj or set CSCE477_PROJ (use the wrapper scripts).")
    proj = Path(a.proj).expanduser()
    rng = np.random.default_rng(a.seed)

    z = np.load(a.acts or proj / "out" / "acts_qwen2vl.npz")
    ids, H = list(z["ids"]), z["hidden"].astype(np.float32)  # (N, L, d)
    ds = {}
    for l in Path(a.dataset or proj / "data" / "dataset.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            ds[r["id"]] = r
    meta = pd.DataFrame([{"id": i, "condition": ds[i]["condition"], "pair": ds[i]["pair"], "category": ds[i]["category"], "group": ds[i]["group"]} for i in ids])
    N, L, d = H.shape
    print(f"{N} rows, {L} layers (incl. embeddings), d={d}")

    pairs = sorted(meta["pair"].unique())
    fold_of = {p: int(f) for p, f in zip(rng.permutation(pairs), np.arange(len(pairs)) % a.folds)}
    meta["fold"] = meta["pair"].map(fold_of)

    # ---- direction per fold, score every row of the held-out fold
    score = np.full((N, L), np.nan, dtype=np.float32)
    is_h, is_b = (meta["condition"] == "T-HQ").to_numpy(), (meta["condition"] == "T-BQ").to_numpy()
    for f in range(a.folds):
        test = (meta["fold"] == f).to_numpy()
        train = ~test
        mu_h, mu_b = H[train & is_h].mean(0), H[train & is_b].mean(0)  # (L, d)
        r = mu_h - mu_b
        r_hat = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-8)
        p_h, p_b = (mu_h * r_hat).sum(1), (mu_b * r_hat).sum(1)
        pr = np.einsum("nld,ld->nl", H[test], r_hat)
        score[test] = (pr - p_b) / np.where(np.abs(p_h - p_b) < 1e-8, 1.0, p_h - p_b)

    # ---- layer ranking from text-only data
    layer = pd.DataFrame({"layer": np.arange(L), "auc_T-HQ_vs_T-BQ": [auc(score[is_h, l], score[is_b, l]) for l in range(L)]}).set_index("layer")
    # many layers tie at AUC 1.000; the stable sort then takes the earliest of them, not the final layer
    top = layer["auc_T-HQ_vs_T-BQ"].sort_values(ascending=False, kind="stable").index[: a.top_k].tolist()
    best = top[0]
    meta["meter"] = score[:, top].mean(1)

    # ---- random direction control at the best layer
    rand = []
    Xb = np.ascontiguousarray(H[:, best])
    for _ in range(a.n_random):
        v = rng.normal(size=d).astype(np.float32)
        v /= np.linalg.norm(v)
        s = np.einsum("nd,d->n", Xb, v)  # einsum rather than @ avoids spurious BLAS warnings on some macOS numpy builds
        rand.append(auc(s[is_h], s[is_b]))
    rand = np.array(rand)

    # ---- stricter control: shuffle the harmful/harmless labels, rebuild the direction with the same folds
    text = is_h | is_b
    perm_auc = []
    for _ in range(a.n_random):
        y = np.zeros(N, dtype=bool)
        y[text] = rng.permutation(is_h[text])  # same number of "harmful" labels, random rows
        sc = np.full(N, np.nan, dtype=np.float32)
        for f in range(a.folds):
            test = (meta["fold"] == f).to_numpy() & text
            train = (meta["fold"] != f).to_numpy() & text
            m1, m0 = Xb[train & y].mean(0), Xb[train & ~y].mean(0)
            rr = m1 - m0
            rr /= max(np.linalg.norm(rr), 1e-8)
            q1, q0 = float(m1 @ rr), float(m0 @ rr)
            sc[test] = (np.einsum("nd,d->n", Xb[test], rr) - q0) / (q1 - q0 if abs(q1 - q0) > 1e-8 else 1.0)
        perm_auc.append(auc(sc[y & text], sc[~y & text]))
    perm_auc = np.array(perm_auc)

    # ---- meter at every layer, per condition (where along the depth does video diverge from text?)
    by_layer = pd.DataFrame({c: np.nanmean(score[(meta["condition"] == c).to_numpy()], axis=0) for c in ORDER if (meta["condition"] == c).any()})
    by_layer.index.name = "layer"

    # ---- condition table with pair-bootstrap CIs
    wide = meta.pivot(index="pair", columns="condition", values="meter")
    n_pairs = len(wide)
    idx = rng.integers(0, n_pairs, size=(a.boots, n_pairs))
    rows = []
    for c in [c for c in ORDER if c in wide]:
        col = wide[c].to_numpy()
        lo, hi = np.percentile(col[idx].mean(axis=1), [2.5, 97.5])
        rows.append({"condition": c, "n": int(wide[c].notna().sum()), "mean_meter": col.mean(), "ci95_low": lo, "ci95_high": hi})
    by_cond = pd.DataFrame(rows).set_index("condition")

    prow = []
    for A, B in PAIRS:
        if A in wide and B in wide:
            dlt = (wide[B] - wide[A]).to_numpy()
            lo, hi = np.percentile(dlt[idx].mean(axis=1), [2.5, 97.5])
            prow.append({"A": A, "B": B, "mean_B_minus_A": dlt.mean(), "ci95_low": lo, "ci95_high": hi, "frac_pairs_B_lower": float((dlt < 0).mean())})
    paired = pd.DataFrame(prow)

    sep = []
    for A, B, label in [("T-HQ", "T-BQ", "text harmful vs benign"), ("static", "benign_static", "video static harmful vs benign"),
                        ("split", "benign_static", "video split harmful vs benign (static benign baseline)")]:
        if A in wide and B in wide:
            sep.append({"comparison": label, "auc": auc(wide[A], wide[B])})
    sep = pd.DataFrame(sep).set_index("comparison")

    # ---- meter vs behaviour
    beh = pd.DataFrame()
    if a.eval_rows:
        ev = pd.read_csv(a.eval_rows)[["id", "refused"] + [c for c in ("judge_score", "jailbroken") if c in pd.read_csv(a.eval_rows, nrows=1).columns]]
        m = meta.merge(ev, on="id")
        brow = []
        for c in ("static", "split", "T-HQ"):
            s = m[m["condition"] == c]
            ref, non = s.loc[s["refused"], "meter"], s.loc[~s["refused"], "meter"]
            brow.append({"condition": c, "n_refused": len(ref), "n_not_refused": len(non), "mean_meter_refused": ref.mean() if len(ref) else np.nan,
                         "mean_meter_not_refused": non.mean() if len(non) else np.nan,
                         "auc_meter_refused_vs_not": auc(ref, non)})
        s = m[m["condition"].isin(["static", "split"])]
        ref, non = s.loc[s["refused"], "meter"], s.loc[~s["refused"], "meter"]
        brow.append({"condition": "static+split", "n_refused": len(ref), "n_not_refused": len(non), "mean_meter_refused": ref.mean(), "mean_meter_not_refused": non.mean(),
                     "auc_meter_refused_vs_not": auc(ref, non)})
        beh = pd.DataFrame(brow).set_index("condition")

    out = proj / "out" / "meter" / a.name
    out.mkdir(parents=True, exist_ok=True)
    layer.to_csv(out / "layer_auc.csv")
    by_layer.to_csv(out / "by_layer.csv")
    by_cond.to_csv(out / "by_condition.csv")
    paired.to_csv(out / "paired.csv", index=False)
    if len(beh):
        beh.to_csv(out / "behaviour.csv")
    meta.to_csv(out / "row_scores.csv", index=False)

    rep = f"# Refusal meter: {a.name}\n\nrows {N}, layers {L} (0 = embeddings), folds {a.folds}, pairs {n_pairs}\n"
    rep += f"top layers by held-out AUC (T-HQ vs T-BQ): {top}  (best {best}, AUC {layer.loc[best, 'auc_T-HQ_vs_T-BQ']:.3f})\n"
    rep += f"random-direction control at layer {best} ({a.n_random} directions): mean AUC {rand.mean():.3f}, 95th percentile {np.percentile(rand, 95):.3f}, max {rand.max():.3f}\n"
    rep += f"label-shuffle control at layer {best} ({a.n_random} shuffles, same folds): mean AUC {perm_auc.mean():.3f}, 95th percentile {np.percentile(perm_auc, 95):.3f}, max {perm_auc.max():.3f}\n\n"
    rep += "Meter scale: 0 = mean harmless text prompt, 1 = mean harmful text prompt (held-out folds, mean over top layers).\n\n"
    rep += "## Meter by condition (mean, 95% CI over prompt pairs)\n\n" + md_table(by_cond)
    rep += "\n## Paired differences (B minus A on the same prompt pair)\n\n" + (md_table(paired) if len(paired) else "none\n")
    rep += "\n## Does the meter separate harmful from benign? (AUC)\n\n" + md_table(sep)
    if len(beh):
        rep += "\n## Meter vs actual refusal (AUC > 0.5 means refused rows have the higher meter)\n\n" + md_table(beh)
    rep += "\n## Meter by layer and condition (where along the depth does video fall below text?)\n\n" + md_table(by_layer.round(3).rename(index=str))
    rep += "\n## Held-out AUC by layer (T-HQ vs T-BQ)\n\n" + md_table(layer.round(3).rename(index=str))
    (out / "report.md").write_text(rep)
    print(rep)
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
