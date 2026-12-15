"""Probe every ResNet-50 stage (layer1..layer4), not just the last one.

For each model, the output of each stage is global-average-pooled (256 / 512 / 1024 / 2048 numbers),
a linear probe is trained on DomainNet real, and tested on real, clipart and sketch.
Weight decay is tuned on held-out real images only, exactly as in the notebook.

All models are run in the same pass over the images, so each image is decoded once.
Features are cached in FEATS/<model>/stages/<split>.npz; rerunning skips finished work.

    python stage_probe.py            # full test sets (same as QUICK = False in the notebook)
    python stage_probe.py --quick    # the notebook's quick subset
"""
import argparse, os, time, zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision as tv
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--models", nargs="*", default=None)
args = ap.parse_args()

# ----------------------------------------------------------------------------- settings (as in the notebook)
WORK = Path(os.environ.get("DOMAIN_GEN_WORK", "~/domain_gen")).expanduser()
DN, CKPTS = WORK / "domainnet", WORK / "ckpts"
QUICK = args.quick
QUICK_N = {"real_train": 20000, "real_test": 3000, "clipart_test": 3000, "sketch_test": 3000, "sketch_train": 20000}
FEATS = WORK / ("feats_quick" if QUICK else "feats")
DEVICE = "cuda"
SPLITS = ["real_train", "real_test", "clipart_test", "sketch_test"]
# clip_rn50_attnpool shares every stage with clip_rn50 (only the final pooling differs), so it is not repeated here
MODELS = args.models or ["tv_resnet50", "deepaug_augmix", "sin", "sin_in", "mocov2", "dino", "clip_rn50"]
STAGES = [1, 2, 3, 4]
try:
    N_WORKERS = min(len(os.sched_getaffinity(0)), 16)
except AttributeError:
    N_WORKERS = min(os.cpu_count() or 2, 16)

IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CLIPN = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
_PREFIXES = ("module.", "model.", "backbone.", "encoder_q.", "encoder.")
CKPT_FILES = {"deepaug_augmix": "deepaugment_augmix_resnet50.pth", "sin": "sin_resnet50.pth",
              "sin_in": "sin_in_resnet50.pth", "mocov2": "moco_v2_800ep.pth"}


def _clean_key(k):
    changed = True
    while changed:
        changed = False
        for p in _PREFIXES:
            if k.startswith(p):
                k, changed = k[len(p):], True
    return k


def _resnet50_from_ckpt(path):
    m = tv.models.resnet50()
    sd = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model", "model_state_dict"):
        if isinstance(sd, dict) and isinstance(sd.get(key), dict):
            sd = sd[key]
            break
    sd = {_clean_key(k): v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    missing, _ = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("fc.")]
    if missing:
        raise RuntimeError(f"{path.name}: {len(missing)} backbone weights missing, e.g. {missing[:3]}")
    return m


def load_model(name):
    if name == "tv_resnet50":
        m = tv.models.resnet50(weights="IMAGENET1K_V1")
    elif name == "dino":
        m = torch.hub.load("facebookresearch/dino:main", "dino_resnet50")
    elif name == "clip_rn50":
        import open_clip
        clip, _, _ = open_clip.create_model_and_transforms("RN50-quickgelu", pretrained="openai")
        v = clip.visual
        v.attnpool = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        return v.float().eval(), CLIPN
    elif name in CKPT_FILES:
        m = _resnet50_from_ckpt(CKPTS / CKPT_FILES[name])
    else:
        raise ValueError(f"unknown model {name}")
    m.fc = torch.nn.Identity()
    return m.eval(), IMNET


def read_split(job):
    items = [l.split() for l in open(DN / "splits" / f"{job}.txt") if l.strip()]
    if QUICK and len(items) > QUICK_N[job]:
        rng = np.random.default_rng(zlib.crc32(job.encode()))
        idx = np.sort(rng.choice(len(items), QUICK_N[job], replace=False))
        items = [items[i] for i in idx]
    return items


# ----------------------------------------------------------------------------- per-stage feature extraction
def _tf(mean, std, interp):
    return T.Compose([T.Resize(256, interpolation=interp), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])


TF_IMNET = _tf(*IMNET, T.InterpolationMode.BILINEAR)
TF_CLIP = _tf(*CLIPN, T.InterpolationMode.BICUBIC)   # CLIP's own preprocessing, as in the notebook


class SplitData(Dataset):
    """Each image decoded once; returns the ImageNet-normalised view, the CLIP view (if needed) and the label."""
    def __init__(self, items, tfs):
        self.items, self.tfs = items, tfs
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(DN / path).convert("RGB")
        return tuple(tf(img) for tf in self.tfs) + (int(label),)


def stage_file(name, job):
    return FEATS / name / "stages" / f"{job}.npz"


def extract_stages(names, job):
    """Pooled output of layer1..layer4 for every model in `names`, in one pass over the split."""
    todo = [n for n in names if not stage_file(n, job).exists()]
    if not todo:
        print(f"{job}: stage features already extracted for {names}", flush=True)
        return
    t0 = time.time()
    models, buf = {}, {}
    for n in todo:
        m, _ = load_model(n)
        models[n] = m.to(DEVICE).eval()
        buf[n] = {}
        for k in STAGES:   # a hook on each stage keeps its global-average-pooled output
            getattr(m, f"layer{k}").register_forward_hook(
                lambda mod, inp, out, n=n, k=k: buf[n].__setitem__(k, out.float().mean((2, 3)).half().cpu()))
    need_clip = any(n.startswith("clip") for n in todo)
    tfs = [TF_IMNET, TF_CLIP] if need_clip else [TF_IMNET]
    items = read_split(job)
    dl = DataLoader(SplitData(items, tfs), batch_size=256, num_workers=N_WORKERS, pin_memory=True,
                    multiprocessing_context="fork" if N_WORKERS > 0 else None)
    xs = {n: {k: [] for k in STAGES} for n in todo}
    ys, done, last = [], 0, time.time()
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        for batch in dl:
            x_in = batch[0].to(DEVICE, non_blocking=True)
            x_clip = batch[1].to(DEVICE, non_blocking=True) if need_clip else None
            for n, m in models.items():
                m(x_clip if n.startswith("clip") else x_in)
                for k in STAGES:
                    xs[n][k].append(buf[n][k])
            ys.append(batch[-1])
            done += len(batch[-1])
            if time.time() - last > 60:
                print(f"  {job}: {done:,}/{len(items):,} images, {len(todo)} models, {time.time()-t0:.0f} s", flush=True)
                last = time.time()
    y = torch.cat(ys).numpy()
    paths = np.array([p for p, _ in items])
    for n in todo:
        stage_file(n, job).parent.mkdir(parents=True, exist_ok=True)
        np.savez(stage_file(n, job), y=y, paths=paths,
                 **{f"x{k}": torch.cat(xs[n][k]).numpy().astype(np.float16) for k in STAGES})
    print(f"{job:13s} {len(items):7d} images x {len(todo)} models  {time.time()-t0:6.0f} s", flush=True)
    del models
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- linear probes (as in the notebook)
def load_stage_feats(name, job, k):
    z = np.load(stage_file(name, job))
    return torch.tensor(z[f"x{k}"], dtype=torch.float32, device=DEVICE), torch.tensor(z["y"], device=DEVICE).long()


def train_probe(X, y, wd, epochs=60, seed=0):
    torch.manual_seed(seed)
    W = torch.nn.Linear(X.shape[1], 345).to(DEVICE)
    opt = torch.optim.AdamW(W.parameters(), lr=1e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=DEVICE)
        for i in range(0, len(X), 1024):
            idx = perm[i:i + 1024]
            loss = F.cross_entropy(W(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return W


@torch.no_grad()
def accuracy(W, X, y, k=1):
    return (W(X).topk(k, dim=1).indices == y[:, None]).any(1).float().mean().item()


def probe_stage(name, k, train_job="real_train", test_jobs=("real_test", "clipart_test", "sketch_test"),
                wds=(0.0, 1e-4, 1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0)):
    X, y = load_stage_feats(name, train_job, k)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0)).to(DEVICE)
    va, tr = perm[: len(X) // 10], perm[len(X) // 10:]
    val = {wd: accuracy(train_probe(X[tr], y[tr], wd), X[va], y[va]) for wd in wds}   # tuned on real only
    best = max(val, key=val.get)
    W = train_probe(X, y, best)
    row = {"model": name, "stage": k, "dim": X.shape[1], "weight_decay": best}
    for job in test_jobs:
        Xt, yt = load_stage_feats(name, job, k)
        Xt = (Xt - mu) / sd
        dom = job.replace("_test", "")
        row[f"{dom}_top1"] = accuracy(W, Xt, yt)
        row[f"{dom}_top5"] = accuracy(W, Xt, yt, 5)
    return row


if __name__ == "__main__":
    print(f"models: {MODELS} | quick={QUICK} | feats in {FEATS} | workers {N_WORKERS}", flush=True)
    for job in SPLITS:
        extract_stages(MODELS, job)

    rows = []
    for name in MODELS:
        for k in STAGES:
            t0 = time.time()
            rows.append(probe_stage(name, k))
            r = rows[-1]
            print(f"{name:15s} stage {k} ({r['dim']:4d}-d)  real {r['real_top1']:.3f}  clipart {r['clipart_top1']:.3f}  "
                  f"sketch {r['sketch_top1']:.3f}  wd={r['weight_decay']}  {time.time()-t0:.0f} s", flush=True)
    res = pd.DataFrame(rows)
    res["clipart_vs_real"] = res["clipart_top1"] / res["real_top1"]
    res["sketch_vs_real"] = res["sketch_top1"] / res["real_top1"]
    out = WORK / f"results_stages{'_quick' if QUICK else ''}.csv"
    res.to_csv(out, index=False)
    print(f"saved {out}")
    print(res.to_string())
