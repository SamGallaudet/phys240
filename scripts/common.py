"""Shared pieces for the follow-up analyses: feature loading, the linear probe (identical to the notebook's),
accuracy metrics, bootstrap confidence intervals, names and colours."""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WORK = Path(os.environ.get("DOMAIN_GEN_WORK", "~/domain_gen")).expanduser()
DN, CKPTS, FEATS = WORK / "domainnet", WORK / "ckpts", WORK / "feats"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_CLASSES = 345
DOMAINS = ["real", "clipart", "sketch"]

# the eight models of the main experiment, then the plain-ResNet baseline family used for "accuracy on the line"
MODELS = ["tv_resnet50", "deepaug_augmix", "sin", "sin_in", "mocov2", "dino", "clip_rn50", "clip_rn50_attnpool"]
BASELINES = ["tv_resnet18", "tv_resnet34", "tv_resnet50", "tv_resnet101", "tv_resnet152"]
LABELS = {"tv_resnet50": "Supervised RN50", "deepaug_augmix": "DeepAug+AugMix", "sin": "SIN", "sin_in": "SIN+IN",
          "mocov2": "MoCo v2", "dino": "DINO", "clip_rn50": "CLIP (avg-pool)", "clip_rn50_attnpool": "CLIP (attn-pool)",
          "tv_resnet18": "RN18", "tv_resnet34": "RN34", "tv_resnet101": "RN101", "tv_resnet152": "RN152",
          "clip_rn50_zeroshot_photo": "CLIP zero-shot (photo prompt)", "clip_rn50_zeroshot_ensemble": "CLIP zero-shot (80 prompts)",
          "clip_rn50_zeroshot_domain": "CLIP zero-shot (domain prompt)"}
# fixed categorical colours (validated colourblind-safe set); a model always keeps its colour
PALETTE = {"tv_resnet50": "#257de0", "deepaug_augmix": "#f47230", "sin": "#00b894", "sin_in": "#f2a600",
           "mocov2": "#ee7fac", "dino": "#008a17", "clip_rn50": "#6a4ce2", "clip_rn50_attnpool": "#b03ca8"}
BASE_COLOR = "#8a8a8a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def class_names():
    names = {}
    for line in open(DN / "splits" / "real_test.txt"):
        p, y = line.split()
        names[int(y)] = p.split("/")[1]
    return [names[i] for i in range(N_CLASSES)]


def load_feats(name, job, device=DEVICE):
    z = np.load(FEATS / name / f"{job}.npz")
    return torch.tensor(z["x"], dtype=torch.float32, device=device), torch.tensor(z["y"], device=device).long()


# ----------------------------------------------------------------------------- probe (unchanged from the notebook)
def train_probe(X, y, wd, epochs=60, seed=0, bs=1024, lr=1e-3):
    torch.manual_seed(seed)
    W = torch.nn.Linear(X.shape[1], N_CLASSES).to(X.device)
    opt = torch.optim.AdamW(W.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator(device=X.device).manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=X.device, generator=g)
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(W(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return W


@torch.no_grad()
def predict(W, X, k=5, bs=8192):
    """top-k class indices, [n, k]"""
    return torch.cat([W(X[i:i + bs]).topk(k, dim=1).indices for i in range(0, len(X), bs)])


@torch.no_grad()
def accuracy(W, X, y, k=1):
    return (predict(W, X, k)[:, :k] == y[:, None]).any(1).float().mean().item()


WDS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0)


def tune_wd(X, y, wds=WDS, seed=0):
    """Weight decay chosen on a held-out tenth of the *training* domain, exactly as in the notebook."""
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0)).to(X.device)
    va, tr = perm[: len(X) // 10], perm[len(X) // 10:]
    val = {wd: accuracy(train_probe(X[tr], y[tr], wd, seed=seed), X[va], y[va]) for wd in wds}
    return max(val, key=val.get), val


def standardize(Xtrain):
    mu, sd = Xtrain.mean(0), Xtrain.std(0) + 1e-6
    return mu, sd


# ----------------------------------------------------------------------------- metrics on per-image correctness
def per_class_mean(correct, y, n_classes=N_CLASSES):
    """mean of `correct` within each class -> [n_classes]"""
    s = np.bincount(y, weights=correct, minlength=n_classes)
    n = np.bincount(y, minlength=n_classes)
    return s / np.maximum(n, 1)


def balanced_accuracy(correct, y):
    return per_class_mean(correct, y).mean()


def bootstrap_ci(correct, y, n_boot=1000, seed=0, balanced=False, idx=None):
    """95% percentile interval over resampled test images. `idx` (n_boot x n) lets several models share the same
    resamples (paired bootstrap); it is generated here if not given."""
    rng = np.random.default_rng(seed)
    n = len(correct)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        ii = rng.integers(0, n, n) if idx is None else idx[b]
        c = correct[ii]
        stats[b] = per_class_mean(c, y[ii]).mean() if balanced else c.mean()
    return np.percentile(stats, 2.5), np.percentile(stats, 97.5), stats


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def inv_logit(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))
