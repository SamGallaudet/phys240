"""Few-shot sketches: add k sketches per class (from sketch_train) to the photo training set and retrain the
linear probe. Shows how fast the photo-to-sketch gap closes. k = 0 is the photo-trained probe; "all" uses the
whole sketch_train split (~140 per class) together with the photos.

Weight decay is the one tuned for the photo-trained probe (results_probe_stats.csv); standardisation uses the
real_train statistics, as for every photo-trained probe. 3 seeds: the sampled sketches and the probe's seed.

    python fewshot_sketch.py
"""
import time
import numpy as np
import pandas as pd
import torch

from common import *

KS = [0, 1, 2, 5, 10, 20, 50, "all"]
SEEDS = [0, 1, 2]
stats = pd.read_csv(WORK / "results_probe_stats.csv")
wds = {r.model: r.weight_decay for r in stats[stats.train == "real"].itertuples()}

rows = []
for m in MODELS:
    t0 = time.time()
    Xp, yp = load_feats(m, "real_train")
    mu, sd = standardize(Xp)
    Xp = (Xp - mu) / sd
    Xs, ys = load_feats(m, "sketch_train")
    Xs = (Xs - mu) / sd
    tests = {d: ((load_feats(m, f"{d}_test")[0] - mu) / sd, load_feats(m, f"{d}_test")[1]) for d in ["sketch", "real"]}
    ys_np = ys.cpu().numpy()
    by_class = [np.where(ys_np == c)[0] for c in range(N_CLASSES)]
    for k in KS:
        accs = {d: [] for d in tests}
        bals = []
        for s in SEEDS:
            if k == 0:
                X, y = Xp, yp
            else:
                r = np.random.default_rng(s)
                if k == "all":
                    idx = np.arange(len(Xs))
                else:
                    idx = np.concatenate([r.choice(c, min(k, len(c)), replace=False) for c in by_class])
                idx = torch.tensor(idx, device=Xp.device)
                X, y = torch.cat([Xp, Xs[idx]]), torch.cat([yp, ys[idx]])
            W = train_probe(X, y, wds[m], seed=s)
            for d, (Xt, yt) in tests.items():
                p = predict(W, Xt, 1)[:, 0]
                accs[d].append((p == yt).float().mean().item())
                if d == "sketch":
                    bals.append(balanced_accuracy((p == yt).float().cpu().numpy(), yt.cpu().numpy()))
        row = {"model": m, "k_per_class": k, "n_sketches": 0 if k == 0 else (len(Xs) if k == "all" else int(sum(min(k, len(c)) for c in by_class))),
               "sketch_top1": np.mean(accs["sketch"]), "sketch_top1_std": np.std(accs["sketch"], ddof=1),
               "sketch_bal": np.mean(bals), "real_top1": np.mean(accs["real"]), "real_top1_std": np.std(accs["real"], ddof=1)}
        rows.append(row)
        print(f"{m:20s} k={str(k):4s} ({row['n_sketches']:6d} sketches)  sketch {100*row['sketch_top1']:.1f}+-{100*row['sketch_top1_std']:.1f}  real {100*row['real_top1']:.1f}", flush=True)
    print(f"  {m} done in {time.time()-t0:.0f} s", flush=True)
    del Xp, Xs, tests
    torch.cuda.empty_cache()
res = pd.DataFrame(rows)
res.to_csv(WORK / "results_fewshot.csv", index=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sk = stats[stats.train == "sketch"].set_index("model")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
xpos = {k: i for i, k in enumerate(KS)}
for ax, col, title in zip(axes, ["sketch_top1", "real_top1"], ["Sketch test top-1", "Real (photo) test top-1"]):
    for m in MODELS:
        d = res[res.model == m]
        x = [xpos[k] for k in d["k_per_class"]]
        ax.errorbar(x, d[col] * 100, yerr=d[f"{col}_std"] * 100, color=PALETTE[m], marker="o", ms=5, lw=1.8, capsize=2, label=LABELS[m])
        if col == "sketch_top1":   # sketch-only probe for reference
            ax.scatter([xpos["all"] + 0.35], [sk.loc[m, "sketch_top1"] * 100], marker="_", s=120, color=PALETTE[m], linewidths=2)
    ax.set_xticks(list(xpos.values()), [str(k) for k in KS] + [], fontsize=9)
    ax.set_xlabel("sketches per class added to the 121k photos" + ("   (ticks at right: sketch-only probe)" if col == "sketch_top1" else ""), color=TEXT2)
    ax.set_ylabel("top-1 (%)", color=TEXT2)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="y", color=GRID, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
fig.suptitle("Few-shot sketches: linear probe on photos + k sketches per class (mean +- std over 3 draws)", x=0.04, ha="left", fontsize=12, color=TEXT)
plt.tight_layout()
plt.savefig(WORK / "results_fewshot.png", dpi=200, bbox_inches="tight")
print("saved results_fewshot.csv, results_fewshot.png")
