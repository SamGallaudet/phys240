"""Zero-shot CLIP on DomainNet real / clipart / sketch: no classifier is trained.

The classifier weights are the CLIP *text* embeddings of the 345 class names. An image is assigned to the
class whose text embedding has the largest cosine similarity with its image embedding.

Three ways of writing the class names are compared:
    photo      "a photo of a {class}."                      (the standard single prompt)
    ensemble   mean of OpenAI's 80 ImageNet prompt templates (the standard prompt ensemble)
    domain     prompt names the domain: "a photo of a {}." for real, "a clipart image of a {}." for clipart,
               "a sketch of a {}." for sketch (each averaged over a few phrasings)

Image embeddings are taken from feats/clip_rn50_attnpool/<split>.npz (CLIP's own attention-pooled 1024-d
embedding, computed in the notebook). A random sample of each split is re-encoded from the JPEGs here to
confirm the cache is what it claims to be; pass --encode to re-encode every image instead of using the cache.

    python zeroshot_clip.py
"""
import os
import argparse, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import open_clip
from open_clip.zero_shot_metadata import OPENAI_IMAGENET_TEMPLATES

ap = argparse.ArgumentParser()
ap.add_argument("--encode", action="store_true", help="re-encode all images instead of using cached features")
ap.add_argument("--check_n", type=int, default=512, help="images per split re-encoded to verify the cache")
args = ap.parse_args()

WORK = Path(os.environ.get("DOMAIN_GEN_WORK", "~/domain_gen")).expanduser()
DN, FEATS = WORK / "domainnet", WORK / "feats" / "clip_rn50_attnpool"
DEVICE = "cuda"
DOMAINS = ["real", "clipart", "sketch"]
CLIPN = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
TF_CLIP = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                     T.ToTensor(), T.Normalize(*CLIPN)])   # same preprocessing the notebook used for the cache

DOMAIN_TEMPLATES = {
    "real":    ["a photo of a {}.", "a picture of a {}.", "a photograph of a {}."],
    "clipart": ["a clipart image of a {}.", "clipart of a {}.", "a cartoon clipart of a {}.", "a clip art drawing of a {}."],
    "sketch":  ["a sketch of a {}.", "a pencil sketch of a {}.", "a black and white sketch of a {}.", "a drawing of a {}."],
}

# ----------------------------------------------------------------------------- model
model, _, _ = open_clip.create_model_and_transforms("RN50-quickgelu", pretrained="openai")
model = model.float().eval().to(DEVICE)
tokenizer = open_clip.get_tokenizer("RN50-quickgelu")

# ----------------------------------------------------------------------------- class names (label order of the split files)
names = {}
for line in open(DN / "splits" / "real_test.txt"):
    p, y = line.split()
    names[int(y)] = p.split("/")[1]
assert sorted(names) == list(range(345))
classnames = [names[i].replace("_", " ") for i in range(345)]    # "aircraft_carrier" -> "aircraft carrier"


@torch.no_grad()
def text_classifier(templates):
    """One L2-normalised text embedding per class: the mean over templates, normalised again."""
    W = []
    for cn in classnames:
        tok = tokenizer([t(cn) if callable(t) else t.format(cn) for t in templates]).to(DEVICE)
        e = model.encode_text(tok)
        e = e / e.norm(dim=-1, keepdim=True)
        e = e.mean(0)
        W.append(e / e.norm())
    return torch.stack(W)   # [345, 1024]


# ----------------------------------------------------------------------------- image embeddings
class Imgs(Dataset):
    def __init__(self, paths):
        self.paths = paths
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        return TF_CLIP(Image.open(DN / self.paths[i]).convert("RGB"))


@torch.no_grad()
def encode_images(paths, bs=256):
    dl = DataLoader(Imgs(paths), batch_size=bs, num_workers=8, pin_memory=True, multiprocessing_context="fork")
    out = []
    for x in dl:
        out.append(model.encode_image(x.to(DEVICE, non_blocking=True)).float().cpu())
    return torch.cat(out)


def image_embeddings(split):
    z = np.load(FEATS / f"{split}.npz")
    paths, y = z["paths"], torch.from_numpy(z["y"])
    fresh_cache = WORK / "feats" / "clip_rn50_zeroshot" / f"{split}.npz"   # fp32 embeddings encoded by this script
    if fresh_cache.exists():
        z2 = np.load(fresh_cache)
        assert (z2["paths"] == paths).all()
        x = torch.from_numpy(z2["x"])
        print(f"  {split}: loaded {len(paths)} fp32 embeddings from {fresh_cache.relative_to(WORK)}")
    elif args.encode:
        t0 = time.time()
        x = encode_images(list(paths))
        fresh_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(fresh_cache, x=x.numpy(), y=y.numpy(), paths=paths)
        print(f"  {split}: encoded {len(paths)} images in {time.time() - t0:.0f}s -> {fresh_cache.relative_to(WORK)}")
    else:
        x = torch.from_numpy(z["x"].astype(np.float32))
        # verify the cache on a random sample
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(len(paths), min(args.check_n, len(paths)), replace=False))
        fresh = encode_images([paths[i] for i in idx])
        cos = torch.nn.functional.cosine_similarity(fresh, x[idx]).numpy()
        print(f"  {split}: cached {len(paths)} embeddings; cosine(fresh, cached) on {len(idx)} images: "
              f"min {cos.min():.4f} mean {cos.mean():.4f}")
        if cos.min() < 0.98:
            raise RuntimeError(f"{split}: cached features do not match freshly encoded CLIP embeddings; rerun with --encode")
    return x / x.norm(dim=-1, keepdim=True), y


@torch.no_grad()
def evaluate(x, y, W):
    logits = (x.to(DEVICE) @ W.T).cpu()          # cosine similarities; the temperature does not change the argmax
    top5 = logits.topk(5, dim=1).indices
    hit = top5 == y[:, None]
    return hit[:, 0].float().mean().item(), hit.any(1).float().mean().item(), logits.argmax(1)


# ----------------------------------------------------------------------------- run
print("image embeddings")
feats = {d: image_embeddings(f"{d}_test") for d in DOMAINS}

print("text classifiers")
W = {
    "photo": text_classifier(["a photo of a {}."]),
    "ensemble": text_classifier(OPENAI_IMAGENET_TEMPLATES),
}
W_domain = {d: text_classifier(DOMAIN_TEMPLATES[d]) for d in DOMAINS}

rows, per_class = [], {}
for variant in ["photo", "ensemble", "domain"]:
    row = {"model": f"clip_rn50_zeroshot_{variant}", "weight_decay": np.nan}
    for d in DOMAINS:
        x, y = feats[d]
        t1, t5, pred = evaluate(x, y, W_domain[d] if variant == "domain" else W[variant])
        row[f"{d}_top1"], row[f"{d}_top5"] = t1, t5
        per_class[(variant, d)] = pd.Series((pred == y).float().numpy()).groupby(y.numpy()).mean().values
    row["clipart_vs_real"] = row["clipart_top1"] / row["real_top1"]
    row["sketch_vs_real"] = row["sketch_top1"] / row["real_top1"]
    rows.append(row)

res = pd.DataFrame(rows).set_index("model")
res.to_csv(WORK / "results_zeroshot.csv")

pc = pd.DataFrame({f"{v}_{d}": per_class[(v, d)] for (v, d) in per_class}, index=[names[i] for i in range(345)])
pc.index.name = "class"
pc.to_csv(WORK / "results_zeroshot_per_class.csv")

# ----------------------------------------------------------------------------- compare with the linear probes
probe = pd.read_csv(WORK / "results_notebook.csv", index_col="model")
both = pd.concat([probe.loc[["tv_resnet50", "clip_rn50", "clip_rn50_attnpool"]], res])
cols = [f"{d}_top{k}" for d in DOMAINS for k in (1, 5)] + ["clipart_vs_real", "sketch_vs_real"]
pd.set_option("display.width", 200)
print("\nTop-1 / top-5 accuracy (%), DomainNet test splits")
print((both[cols] * 100).round(1).to_string())
both.to_csv(WORK / "results_zeroshot_vs_probe.csv")

# ----------------------------------------------------------------------------- plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"real": "#257de0", "clipart": "#f47230", "sketch": "#00b894"}
LABELS = {"tv_resnet50": "Supervised RN50\nlinear probe", "clip_rn50": "CLIP avg-pool\nlinear probe",
          "clip_rn50_attnpool": "CLIP attn-pool\nlinear probe", "clip_rn50_zeroshot_photo": "CLIP zero-shot\n\"a photo of a {}\"",
          "clip_rn50_zeroshot_ensemble": "CLIP zero-shot\n80-prompt ensemble", "clip_rn50_zeroshot_domain": "CLIP zero-shot\ndomain prompt"}
fig, ax = plt.subplots(figsize=(1.6 * len(both) + 2, 4.8))
x, w = np.arange(len(both)), 0.26
for i, dom in enumerate(DOMAINS):
    vals = both[f"{dom}_top1"].values * 100
    ax.bar(x + (i - 1) * w, vals, w - 0.02, color=COLORS[dom], label=dom.capitalize(), zorder=2)
    for xi, v in zip(x, vals):
        ax.annotate(f"{v:.0f}", (xi + (i - 1) * w, v), ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")
ax.axvline(2.5, color="#999", lw=0.8, ls="--")
ax.text(2.55, 102, "no classifier trained →", fontsize=8, color="#555", va="top")
ax.set_xticks(x, [LABELS.get(m, m) for m in both.index], fontsize=8)
ax.set_ylabel("Top-1 accuracy (%)")
ax.set_title("DomainNet: linear probes (trained on real) vs. CLIP zero-shot (text encoder as classifier)", loc="left", fontsize=10, pad=26)
ax.grid(axis="y", color="#e5e5e5", zorder=0)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.set_ylim(0, 108)
ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9, borderaxespad=0.2)
plt.tight_layout()
plt.savefig(WORK / "results_zeroshot.png", dpi=200)
print(f"\nwrote results_zeroshot.csv, results_zeroshot_per_class.csv, results_zeroshot_vs_probe.csv, results_zeroshot.png in {WORK}")
