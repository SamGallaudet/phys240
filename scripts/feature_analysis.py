"""Quantitative comparison of the frozen features (no t-SNE).

1. Linear CKA between every pair of models, separately on photos (real_test) and sketches (sketch_test).
2. Photo-sketch alignment within each model: for each class, the cosine similarity between its mean photo
   feature and its mean sketch feature, in the probe's coordinates (standardised with the real_train mean/std,
   which is what the photo-trained probe sees). Reported with the mean cosine to the *other* classes' photo
   means, the margin between the two, and the fraction of classes whose sketch mean is nearest to its own
   photo mean (nearest-class-mean accuracy, 345-way, zero parameters).
3. Domain classifier: a logistic-regression probe predicting photo vs sketch (and photo vs clipart) from the
   features, trained on n examples per domain and tested on the held-out test splits (balanced accuracy).
   The more style information the features keep, the easier this is, especially from few examples.

    python feature_analysis.py
"""
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import *

ALL = MODELS + [m for m in BASELINES if m not in MODELS and (FEATS / m / "sketch_test.npz").exists()]
N_SUB = 10000
rng = np.random.default_rng(0)


def subset(name, job, n, seed):
    X, y = load_feats(name, job)
    r = np.random.default_rng(seed)
    idx = torch.tensor(np.sort(r.choice(len(X), min(n, len(X)), replace=False)), device=X.device)
    return X[idx], y[idx]


# ----------------------------------------------------------------------------- 1. linear CKA
@torch.no_grad()
def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    X = X.double(); Y = Y.double()
    hsic = (X.T @ Y).norm() ** 2
    return (hsic / ((X.T @ X).norm() * (Y.T @ Y).norm())).item()


cka = {}
for d in ["real", "sketch"]:
    feats = {m: subset(m, f"{d}_test", N_SUB, 0)[0] for m in ALL}
    M = np.eye(len(ALL))
    for i, a in enumerate(ALL):
        for j, b in enumerate(ALL):
            if j > i:
                M[i, j] = M[j, i] = linear_cka(feats[a], feats[b])
    cka[d] = pd.DataFrame(M, index=ALL, columns=ALL)
    cka[d].to_csv(WORK / f"results_cka_{d}.csv")
    del feats
    torch.cuda.empty_cache()
# the same model on photos vs on sketches is not a CKA question (different inputs), so only cross-model CKA is reported
print("linear CKA on photos:\n", cka["real"].round(2).to_string())
print("linear CKA on sketches:\n", cka["sketch"].round(2).to_string())

# ----------------------------------------------------------------------------- 2. photo-sketch class-mean alignment
rows, per_class = [], {}
for m in ALL:
    Xtr, ytr = load_feats(m, "real_train")
    mu, sd = standardize(Xtr)
    del Xtr
    means = {}
    for d in DOMAINS:
        X, y = load_feats(m, f"{d}_test")
        X = (X - mu) / sd
        means[d] = torch.stack([X[y == c].mean(0) for c in range(N_CLASSES)])
        del X
    P = F.normalize(means["real"], dim=1)
    row = {"model": m}
    for d in ["sketch", "clipart"]:
        S = F.normalize(means[d], dim=1)
        C = S @ P.T                                        # [345 sketch classes, 345 photo classes]
        same = C.diag()
        other = (C.sum(1) - same) / (N_CLASSES - 1)
        ncm = (C.argmax(1) == torch.arange(N_CLASSES, device=C.device)).float().mean().item()
        # domain offset: how far the sketch cloud sits from the photo cloud, relative to within-class spread
        row.update({f"{d}_cos_same": same.mean().item(), f"{d}_cos_other": other.mean().item(),
                    f"{d}_cos_margin": (same - other).mean().item(), f"{d}_ncm_acc": ncm,
                    f"{d}_cos_same_std": same.std().item()})
        per_class[f"{m}|{d}"] = same.cpu().numpy()
    rows.append(row)
    print(f"{m:20s} sketch: cos(same) {row['sketch_cos_same']:.3f}  cos(other) {row['sketch_cos_other']:.3f}  "
          f"margin {row['sketch_cos_margin']:.3f}  NCM acc {100*row['sketch_ncm_acc']:.1f}%   "
          f"clipart: cos(same) {row['clipart_cos_same']:.3f} NCM {100*row['clipart_ncm_acc']:.1f}%", flush=True)
    torch.cuda.empty_cache()
align = pd.DataFrame(rows)
align.to_csv(WORK / "results_alignment.csv", index=False)
pd.DataFrame(per_class, index=class_names()).rename_axis("class").to_csv(WORK / "results_alignment_per_class.csv")

# ----------------------------------------------------------------------------- 3. domain classifier
def train_logreg(X, y, wd=1e-3, epochs=500, seed=0):
    torch.manual_seed(seed)
    w = torch.nn.Linear(X.shape[1], 1).to(X.device)
    opt = torch.optim.AdamW(w.parameters(), lr=1e-2, weight_decay=wd)
    for _ in range(epochs):
        loss = F.binary_cross_entropy_with_logits(w(X).squeeze(1), y.float())
        opt.zero_grad(); loss.backward(); opt.step()
    return w


NS = [10, 50, 200, 1000, 5000]
drows = []
for m in ALL:
    Xtr, _ = load_feats(m, "real_train")
    mu, sd = standardize(Xtr)
    Xtr = (Xtr - mu) / sd
    tests = {d: (subset(m, f"{d}_test", 10000, 1)[0] - mu) / sd for d in DOMAINS}
    for other in ["sketch", "clipart"]:
        other_train = f"{other}_train" if (FEATS / m / f"{other}_train.npz").exists() else None
        if other_train is None:   # no clipart_train features: train on half of a 10k test subset, test on the other half
            Xo_all = tests[other]
            Xo_tr, Xo_te = Xo_all[:5000], Xo_all[5000:]
            Xr_te = tests["real"][5000:]
        else:
            Xo_tr = (load_feats(m, other_train)[0] - mu) / sd
            Xo_te, Xr_te = tests[other], tests["real"]
        for n in NS:
            accs = []
            for s in range(3):
                r = np.random.default_rng(s)
                nn_ = min(n, len(Xo_tr))
                ir = torch.tensor(r.choice(len(Xtr), nn_, replace=False), device=Xtr.device)
                io = torch.tensor(r.choice(len(Xo_tr), nn_, replace=False), device=Xtr.device)
                X = torch.cat([Xtr[ir], Xo_tr[io]]); y = torch.cat([torch.zeros(nn_), torch.ones(nn_)]).to(X.device)
                w = train_logreg(X, y, seed=s)
                with torch.no_grad():
                    acc_r = (w(Xr_te).squeeze(1) < 0).float().mean().item()
                    acc_o = (w(Xo_te).squeeze(1) > 0).float().mean().item()
                accs.append((acc_r + acc_o) / 2)
            drows.append({"model": m, "other_domain": other, "n_per_domain": n, "bal_acc": np.mean(accs), "bal_acc_std": np.std(accs, ddof=1)})
        print(f"{m:20s} photo-vs-{other:8s} " + "  ".join(f"n={r['n_per_domain']}: {100*r['bal_acc']:.1f}" for r in drows if r["model"] == m and r["other_domain"] == other), flush=True)
    del Xtr, tests
    torch.cuda.empty_cache()
dom = pd.DataFrame(drows)
dom.to_csv(WORK / "results_domain_classifier.csv", index=False)

# ----------------------------------------------------------------------------- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

main = [m for m in ALL if m in MODELS]
fig, axes = plt.subplots(1, 4, figsize=(21, 5), gridspec_kw={"width_ratios": [1.1, 1.1, 1, 1]})
cmap = LinearSegmentedColormap.from_list("seq", ["#f4f6fb", "#257de0", "#0b2a5c"])
for ax, d, title in zip(axes[:2], ["real", "sketch"], ["Linear CKA between models, photos", "Linear CKA between models, sketches"]):
    M = cka[d].loc[main, main].values
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(main)):
        for j in range(len(main)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(len(main)), [LABELS[m] for m in main], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(main)), [LABELS[m] for m in main], fontsize=8)
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
fig.colorbar(im, ax=axes[:2], fraction=0.02, pad=0.01).set_label("CKA (1 = identical representation)", color=TEXT2)

ax = axes[2]
a = align.set_index("model").loc[main]
yy = np.arange(len(main))
ax.barh(yy, a["sketch_cos_same"] * 1, color=[PALETTE[m] for m in main], height=0.55, zorder=2, label="own class")
ax.scatter(a["sketch_cos_other"], yy, marker="|", s=250, color=TEXT, zorder=3, label="other classes (mean)")
for y_, m in zip(yy, main):
    ax.text(a.loc[m, "sketch_cos_same"] + 0.01, y_, f"NCM {100*a.loc[m, 'sketch_ncm_acc']:.0f}%", va="center", fontsize=8, color=TEXT2)
ax.set_yticks(yy, [LABELS[m] for m in main], fontsize=8)
ax.invert_yaxis()
ax.set_xlim(min(0, a["sketch_cos_other"].min() - 0.05), 1.0)
ax.set_xlabel("cosine(mean sketch feature, mean photo feature), per class", color=TEXT2)
ax.set_title("Photo-sketch alignment of class means", loc="left", fontsize=10.5, color=TEXT)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.grid(axis="x", color=GRID, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

ax = axes[3]
for m in main:
    dd = dom[(dom.model == m) & (dom.other_domain == "sketch")]
    ax.plot(dd["n_per_domain"], dd["bal_acc"] * 100, marker="o", ms=5, color=PALETTE[m], label=LABELS[m], lw=1.8)
ax.set_xscale("log")
ax.set_xlabel("training images per domain", color=TEXT2)
ax.set_ylabel("balanced accuracy (%)", color=TEXT2)
ax.set_title("Domain classifier: photo vs sketch from frozen features", loc="left", fontsize=10.5, color=TEXT)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
ax.grid(axis="y", color=GRID, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.savefig(WORK / "results_features.png", dpi=200, bbox_inches="tight")
print("saved results_cka_real.csv, results_cka_sketch.csv, results_alignment.csv, results_alignment_per_class.csv, results_domain_classifier.csv, results_features.png")
