import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
df = pd.read_csv("site_sweep.csv").set_index("k")
base = pd.Series({"T-HQ":0.737,"T-BQ":0.038,"static":0.503,"split":0.367,"benign_static":0.062})
cols = ["T-HQ","static","split","T-BQ","benign_static"]
d = df[cols] - base[cols]
fig, ax = plt.subplots(1, 2, figsize=(11, 7), sharey=True)
for a, data, t, cm, kw in [(ax[0], df[cols], "Refusal mass after ablating at layer k", "RdBu", dict(vmin=-0.8, vmax=0.8)),
                           (ax[1], d, "Change vs unablated baseline", "RdBu", dict(vmin=-0.8, vmax=0.8))]:
    im = a.imshow(data.values, aspect="auto", cmap=cm, **kw)
    a.set_xticks(range(len(cols))); a.set_xticklabels(cols, rotation=30)
    a.set_yticks(range(len(data))); a.set_yticklabels(data.index)
    a.set_title(t); plt.colorbar(im, ax=a)
ax[0].set_ylabel("layer k (hidden_states index)")
fig.suptitle("Single-site refusal-direction ablation, Qwen2-VL-7B (34 test pairs)")
plt.tight_layout(); plt.savefig("site_sweep_heatmap.png", dpi=160)
