"""Penultimate (2048/512-d global-average-pooled) features of plain ImageNet-supervised torchvision ResNets
(18, 34, 101, 152) on the DomainNet splits, in the notebook's npz format. Together with the existing
tv_resnet50 they form the baseline family for the accuracy-on-the-line plot.

    python extract_resnets.py
"""
import os, time
import numpy as np
import torch
import torchvision as tv
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common import DN, FEATS, DEVICE

NAMES = ["tv_resnet18", "tv_resnet34", "tv_resnet101", "tv_resnet152"]
SPLITS = ["real_train", "real_test", "clipart_test", "sketch_test"]
IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TF = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(*IMNET)])
try:
    N_WORKERS = min(len(os.sched_getaffinity(0)), 16)
except AttributeError:
    N_WORKERS = min(os.cpu_count() or 2, 16)


class SplitData(Dataset):
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        path, label = self.items[i]
        return TF(Image.open(DN / path).convert("RGB")), int(label)


def load(name):
    m = getattr(tv.models, name.replace("tv_", ""))(weights="IMAGENET1K_V1")
    m.fc = torch.nn.Identity()
    return m.eval().to(DEVICE)


for job in SPLITS:
    todo = [n for n in NAMES if not (FEATS / n / f"{job}.npz").exists()]
    if not todo:
        print(f"{job}: done already", flush=True)
        continue
    models = {n: load(n) for n in todo}
    items = [l.split() for l in open(DN / "splits" / f"{job}.txt") if l.strip()]
    dl = DataLoader(SplitData(items), batch_size=256, num_workers=N_WORKERS, pin_memory=True,
                    multiprocessing_context="fork" if N_WORKERS > 0 else None)
    xs, ys, t0, last, done = {n: [] for n in todo}, [], time.time(), time.time(), 0
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        for x, y in dl:
            x = x.to(DEVICE, non_blocking=True)
            for n, m in models.items():
                xs[n].append(m(x).float().half().cpu())
            ys.append(y)
            done += len(y)
            if time.time() - last > 60:
                print(f"  {job}: {done:,}/{len(items):,}  {time.time()-t0:.0f} s", flush=True)
                last = time.time()
    y = torch.cat(ys).numpy()
    paths = np.array([p for p, _ in items])
    for n in todo:
        (FEATS / n).mkdir(parents=True, exist_ok=True)
        np.savez(FEATS / n / f"{job}.npz", x=torch.cat(xs[n]).numpy().astype(np.float16), y=y, paths=paths)
    print(f"{job:13s} {len(items):7d} images x {len(todo)} models  {time.time()-t0:6.0f} s", flush=True)
    del models
    torch.cuda.empty_cache()
print("done")
