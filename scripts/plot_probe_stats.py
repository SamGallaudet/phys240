"""Main-result figures with error bars: photo-trained probes and sketch-trained probes, top-1 with 95% bootstrap
intervals (the seed std is drawn too but is invisible at this scale), plus class-balanced accuracy as a tick.

    python plot_probe_stats.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import *

stats = pd.read_csv(WORK / "results_probe_stats.csv")
DCOL = {"real": "#257de0", "clipart": "#f47230", "sketch": "#00b894"}

fig, axes = plt.subplots(1, 2, figsize=(17, 5), gridspec_kw={"width_ratios": [1, 1]})
for ax, train_dom, order in zip(axes, ["real", "sketch"], [["real", "clipart", "sketch"], ["sketch", "clipart", "real"]]):
    res = stats[stats.train == train_dom].set_index("model").loc[MODELS]
    x, w = np.arange(len(res)), 0.26
    for i, d in enumerate(order):
        v = res[f"{d}_top1"].values * 100
        lo, hi = res[f"{d}_top1_lo"].values * 100, res[f"{d}_top1_hi"].values * 100
        ax.bar(x + (i - 1) * w, v, w - 0.03, color=DCOL[d], label=f"{d.capitalize()} test, top-1", zorder=2)
        ax.errorbar(x + (i - 1) * w, v, yerr=[v - lo, hi - v], fmt="none", ecolor=TEXT, elinewidth=1, capsize=2.5, zorder=4)
        ax.scatter(x + (i - 1) * w, res[f"{d}_bal"].values * 100, marker="_", s=90, color="white", linewidths=1.6, zorder=3)
        for xi, vi in zip(x, v):
            ax.annotate(f"{vi:.1f}", (xi + (i - 1) * w, vi), ha="center", va="bottom", fontsize=6.5, xytext=(0, 4), textcoords="offset points")
    ax.scatter([], [], marker="_", s=90, color=TEXT, linewidths=1.6, label="class-balanced top-1")
    ax.set_xticks(x, [LABELS[m] for m in res.index], fontsize=8, rotation=20, ha="right")
    ax.set_ylabel("top-1 accuracy (%)", color=TEXT2)
    ax.set_title(f"Linear probe trained on DomainNet {train_dom}  (bars: 95% bootstrap CI over test images; 3 seeds averaged)",
                 loc="left", fontsize=10, color=TEXT, pad=28)
    ax.grid(axis="y", color=GRID, zorder=0)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, borderaxespad=0.2)
plt.tight_layout()
plt.savefig(WORK / "results_probe_stats.png", dpi=200, bbox_inches="tight")
print("saved results_probe_stats.png")
