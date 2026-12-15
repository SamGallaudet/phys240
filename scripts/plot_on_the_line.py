"""Accuracy on the line (Taori et al. 2020; Miller et al. 2021): sketch accuracy against photo accuracy on logit
axes. The plain ImageNet-supervised ResNet family (18/34/50/101/152, linear probes on DomainNet real) gives
the baseline trend; a model above it has effective robustness. Also shown: the stage probes of every model
(small faint points), CLIP zero-shot, and the sketch-trained probes.

Second figure: the per-class version, 345 points per model (per-class photo accuracy vs per-class sketch
accuracy of the photo-trained probe, mean of 3 seeds), with the per-class baseline trend fitted on the
ResNet family's 345 x 5 points.

    python plot_on_the_line.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import *

stats = pd.read_csv(WORK / "results_probe_stats.csv")
real = stats[stats.train == "real"].set_index("model")
sketch_tr = stats[stats.train == "sketch"].set_index("model")
pc = pd.read_csv(WORK / "results_probe_per_class.csv", index_col="class")
stages = pd.read_csv(WORK / "results_stages.csv")
zs = pd.read_csv(WORK / "results_zeroshot.csv", index_col="model")
base = [m for m in BASELINES if m in real.index]
assert len(base) >= 3, f"need the plain ResNet family, have {base}"

# ----------------------------------------------------------------------------- baseline fit in logit space
bx, by = logit(real.loc[base, "real_top1"]), logit(real.loc[base, "sketch_top1"])
slope, intercept = np.polyfit(bx, by, 1)
# also fit on the family's stage probes + final probes (more points, as in Miller et al.'s "all layers" variant)
st_base = stages[stages.model == "tv_resnet50"]
print(f"baseline line (logit): sketch = {slope:.3f} * photo + {intercept:.3f}   fitted on {base}")


def eff_rob(m, x, y):
    """effective robustness: observed sketch accuracy minus the baseline's prediction at the same photo accuracy (points)"""
    return 100 * (y - inv_logit(slope * logit(x) + intercept))


ticks = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def logit_axes(ax, xt=ticks, yt=ticks):
    ax.set_xticks(logit(xt), [f"{100*t:.0f}" for t in xt])
    ax.set_yticks(logit(yt), [f"{100*t:.0f}" for t in yt])
    ax.grid(color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2)


fig, ax = plt.subplots(figsize=(8.5, 7.2))
xs = np.linspace(logit(0.02), logit(0.95), 50)
ax.plot(xs, xs, color="#bbbbbb", lw=1, ls=":", zorder=1, label="y = x (no drop)")
ax.plot(xs, slope * xs + intercept, color=BASE_COLOR, lw=2, zorder=2, label=f"baseline: plain ResNets (slope {slope:.2f})")
# stage probes, faint
for m in stages.model.unique():
    d = stages[(stages.model == m)]
    ax.scatter(logit(d.real_top1), logit(d.sketch_top1), s=14, color=PALETTE.get(m, BASE_COLOR), alpha=0.45, zorder=3, marker="s")
    for _, r in d.iterrows():
        if r.stage < 4:
            ax.annotate(f"s{int(r.stage)}", (logit(r.real_top1), logit(r.sketch_top1)), fontsize=5.5, color=PALETTE.get(m, BASE_COLOR), alpha=0.8, xytext=(2, 1), textcoords="offset points")
# plain ResNet family
for m in base:
    r = real.loc[m]
    ax.scatter(logit(r.real_top1), logit(r.sketch_top1), s=70, color=BASE_COLOR if m != "tv_resnet50" else PALETTE[m], marker="o", edgecolor="white", lw=1, zorder=5)
    ax.annotate(LABELS[m], (logit(r.real_top1), logit(r.sketch_top1)), fontsize=8, color=TEXT2 if m != "tv_resnet50" else TEXT, xytext=(6, -8), textcoords="offset points")
# main models with bootstrap error bars
for m in MODELS:
    if m == "tv_resnet50":
        continue
    r = real.loc[m]
    x, y = logit(r.real_top1), logit(r.sketch_top1)
    ax.errorbar(x, y, xerr=[[x - logit(r.real_top1_lo)], [logit(r.real_top1_hi) - x]],
                yerr=[[y - logit(r.sketch_top1_lo)], [logit(r.sketch_top1_hi) - y]], color=PALETTE[m], fmt="o", ms=8, mec="white", mew=1, capsize=2, zorder=6)
    ax.annotate(f"{LABELS[m]}  (+{eff_rob(m, r.real_top1, r.sketch_top1):.1f})", (x, y), fontsize=8.5, color=TEXT, xytext=(7, 2), textcoords="offset points", zorder=7)
# CLIP zero-shot
for m, mk in [("clip_rn50_zeroshot_photo", "^"), ("clip_rn50_zeroshot_ensemble", "v"), ("clip_rn50_zeroshot_domain", "D")]:
    r = zs.loc[m]
    ax.scatter(logit(r.real_top1), logit(r.sketch_top1), s=75, color=PALETTE["clip_rn50_attnpool"], marker=mk, edgecolor="white", lw=1, zorder=6)
    ax.annotate(f"{LABELS[m]}  (+{eff_rob(m, r.real_top1, r.sketch_top1):.1f})", (logit(r.real_top1), logit(r.sketch_top1)), fontsize=8, color=TEXT, xytext=(7, -3), textcoords="offset points")
logit_axes(ax)
ax.set_xlim(logit(0.3), logit(0.9)); ax.set_ylim(logit(0.03), logit(0.7))
ax.set_xlabel("DomainNet real (photo) top-1, % (logit scale)", color=TEXT2)
ax.set_ylabel("DomainNet sketch top-1, % (logit scale)", color=TEXT2)
ax.set_title("Accuracy on the line: sketch vs photo accuracy of linear probes trained on photos\n"
             "(label: effective robustness in points above the plain-ResNet line; small squares: stage 1-3 probes; bars: 95% bootstrap CI)",
             loc="left", fontsize=10, color=TEXT)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
plt.tight_layout()
plt.savefig(WORK / "results_on_the_line.png", dpi=200, bbox_inches="tight")

# effective robustness table
er = []
for m in list(real.index):
    r = real.loc[m]
    er.append({"model": m, "probe": "photo-trained", "real_top1": r.real_top1, "sketch_top1": r.sketch_top1,
               "sketch_predicted_by_line": inv_logit(slope * logit(r.real_top1) + intercept), "effective_robustness_pts": eff_rob(m, r.real_top1, r.sketch_top1)})
for m in zs.index:
    r = zs.loc[m]
    er.append({"model": m, "probe": "zero-shot", "real_top1": r.real_top1, "sketch_top1": r.sketch_top1,
               "sketch_predicted_by_line": inv_logit(slope * logit(r.real_top1) + intercept), "effective_robustness_pts": eff_rob(m, r.real_top1, r.sketch_top1)})
er = pd.DataFrame(er)
er.to_csv(WORK / "results_effective_robustness.csv", index=False)
print(er.round(3).to_string())

# ----------------------------------------------------------------------------- per-class version
names = list(pc.index)
# per-class baseline: fit on all (class, ResNet) points of the family, in logit space (classes at 0 or 1 are clipped)
bxs = np.concatenate([logit(pc[f"{m}|real|real"].values) for m in base])
bys = np.concatenate([logit(pc[f"{m}|real|sketch"].values) for m in base])
ok = np.isfinite(bxs) & np.isfinite(bys)
cs, ci = np.polyfit(bxs[ok], bys[ok], 1)
print(f"per-class baseline line (logit): sketch = {cs:.3f} * photo + {ci:.3f}")
show = [m for m in MODELS]
fig, axes = plt.subplots(2, 4, figsize=(18, 9), sharex=True, sharey=True)
xs = np.linspace(logit(0.01), logit(0.995), 50)
for ax, m in zip(axes.flat, show):
    x, y = pc[f"{m}|real|real"].values, pc[f"{m}|real|sketch"].values
    ax.plot(xs, xs, color="#cccccc", lw=0.8, ls=":", zorder=1)
    ax.plot(xs, cs * xs + ci, color=BASE_COLOR, lw=1.5, zorder=2)
    resid = logit(y) - (cs * logit(x) + ci)
    ax.scatter(logit(x), logit(y), s=11, color=PALETTE[m], alpha=0.6, edgecolor="none", zorder=3)
    above = (resid > 0).mean()
    ax.set_title(f"{LABELS[m]}: {100*above:.0f}% of classes above the line, median residual {np.median(resid):+.2f}", loc="left", fontsize=9, color=TEXT)
    # label the classes that transfer best / worst relative to the line
    order = np.argsort(resid)
    for i in list(order[:3]) + list(order[-3:]):
        ax.annotate(names[i], (logit(x[i]), logit(y[i])), fontsize=6, color=TEXT2, xytext=(3, 0), textcoords="offset points")
    logit_axes(ax, xt=[0.05, 0.2, 0.5, 0.8, 0.95], yt=[0.01, 0.05, 0.2, 0.5, 0.8, 0.95])
ax.set_xlim(logit(0.02), logit(0.995)); ax.set_ylim(logit(0.005), logit(0.98))
for ax in axes[1]:
    ax.set_xlabel("per-class photo top-1, % (logit)", color=TEXT2)
for ax in axes[:, 0]:
    ax.set_ylabel("per-class sketch top-1, % (logit)", color=TEXT2)
fig.suptitle("Per-class accuracy on the line: 345 classes per model, photo-trained probe (grey line: fit on the plain ResNet family's classes)", x=0.03, ha="left", fontsize=12, color=TEXT)
plt.tight_layout()
plt.savefig(WORK / "results_on_the_line_per_class.png", dpi=200, bbox_inches="tight")

# which classes transfer: residual averaged over the 8 models
R = pd.DataFrame({m: logit(pc[f"{m}|real|sketch"].values) - (cs * logit(pc[f"{m}|real|real"].values) + ci) for m in show}, index=names)
R["mean_residual"] = R.mean(1)
R["photo_acc_mean"] = np.mean([pc[f"{m}|real|real"].values for m in show], 0)
R["sketch_acc_mean"] = np.mean([pc[f"{m}|real|sketch"].values for m in show], 0)
R.sort_values("mean_residual").rename_axis("class").to_csv(WORK / "results_per_class_transfer.csv")
print("classes that transfer worst (mean logit residual over models):", list(R.sort_values("mean_residual").index[:12]))
print("classes that transfer best:", list(R.sort_values("mean_residual").index[-12:]))
print("saved results_on_the_line.png, results_on_the_line_per_class.png, results_effective_robustness.csv, results_per_class_transfer.csv")
