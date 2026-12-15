"""Plot photo-to-sketch transfer by depth: one line per model, x = ResNet-50 stage.

    python plot_stages.py [results_stages.csv] [out.png]
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WORK = Path(os.environ.get("DOMAIN_GEN_WORK", "~/domain_gen")).expanduser()
src = Path(sys.argv[1]) if len(sys.argv) > 1 else WORK / "results_stages.csv"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".png")
res = pd.read_csv(src)

LABELS = {"tv_resnet50": "Supervised", "deepaug_augmix": "DeepAug+AugMix", "sin": "SIN", "sin_in": "SIN+IN",
          "mocov2": "MoCo v2", "dino": "DINO", "clip_rn50": "OpenAI CLIP"}
# fixed categorical order (validated colorblind-safe set); a model always keeps its colour
ORDER = ["tv_resnet50", "deepaug_augmix", "sin", "sin_in", "mocov2", "dino", "clip_rn50"]
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
COLOR = dict(zip(ORDER, PALETTE))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

models = [m for m in ORDER if m in set(res["model"])] + sorted(set(res["model"]) - set(ORDER))
stages = sorted(res["stage"].unique())
dims = {k: int(res.loc[res["stage"] == k, "dim"].iloc[0]) for k in stages}
quick = "quick" in src.name

PANELS = [("real_top1", "Real (photos) top-1", "%"),
          ("sketch_top1", "Sketch top-1", "%"),
          ("sketch_vs_real", "Sketch ÷ real: share of photo accuracy kept", "%")]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, (col, title, unit) in zip(axes, PANELS):
    ends = []
    for m in models:
        d = res[res["model"] == m].sort_values("stage")
        y = d[col].values * 100
        ax.plot(d["stage"], y, color=COLOR.get(m, "#888888"), lw=2, marker="o", ms=7, mec="white", mew=2,
                solid_joinstyle="round", solid_capstyle="round", label=LABELS.get(m, m), zorder=3)
        ends.append((y[-1], m))
    # direct labels at the line ends, on the transfer panel only (the legend carries identity elsewhere);
    # labels are pushed apart just enough not to overlap, with a thin leader back to the line
    if col == PANELS[-1][0]:
        lo, hi = ax.get_ylim()
        step = (hi - lo) * 0.06
        ends.sort()
        placed = []
        for v, m in ends:
            placed.append(v if not placed else max(v, placed[-1] + step))
        ax.set_ylim(lo, max(hi, placed[-1] + step))
        for (v, m), p in zip(ends, placed):
            xe = stages[-1]
            ax.annotate(LABELS.get(m, m), (xe, v), xytext=(xe + 0.15, p), textcoords="data", fontsize=8.5,
                        color=TEXT, va="center", ha="left", zorder=4,
                        arrowprops=dict(arrowstyle="-", color=COLOR.get(m, "#888888"), lw=0.8, shrinkA=0, shrinkB=3)
                        if abs(p - v) > 1e-9 else None)
    ax.set_xlim(stages[0] - 0.2, stages[-1] + (1.1 if col == PANELS[-1][0] else 0.3))
    ax.set_xticks(stages, [f"stage {k}\n({dims[k]}-d)" for k in stages], fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_ylabel(unit, color=TEXT2)
    ax.grid(axis="y", color=GRID, lw=1, zorder=0)
    ax.tick_params(colors=TEXT2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
axes[1].set_xlabel("ResNet-50 stage (global-average-pooled output)", color=TEXT2)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=len(models), loc="lower left", bbox_to_anchor=(0.04, 0.905), fontsize=9)
fig.suptitle("Photo-to-sketch transfer by depth: linear probe trained on DomainNet real at each stage"
             + ("  (quick subset)" if quick else ""), x=0.04, y=0.995, ha="left", fontsize=12, color=TEXT)
plt.tight_layout(rect=(0, 0, 1, 0.9))
plt.savefig(out, dpi=200, bbox_inches="tight")
print(f"saved {out}")
