"""Linear probes with error bars and class-balanced accuracy.

For every model and both training domains (real = photo-trained probe, sketch = sketch-trained probe):
  * weight decay is tuned once on a held-out tenth of the training domain (as in the notebook),
  * three probes are trained with different seeds (initialisation and batch order),
  * each is tested on real, clipart and sketch: top-1, top-5 and class-balanced top-1 (mean per-class recall),
  * mean +- std over seeds, and a 95% bootstrap interval over test images (1000 resamples of the per-image
    correctness averaged over the three seeds). The same resamples are used for every model, so differences
    between two models get a *paired* interval (results_probe_pairwise.csv).
Per-image predictions are kept in preds/ so later analyses (per-class plots) need no retraining.

    python probe_stats.py                       # the 8 main models, both training domains
    python probe_stats.py --models tv_resnet18 tv_resnet34 tv_resnet101 tv_resnet152 --train real
"""
import argparse, itertools, time
import numpy as np
import pandas as pd
import torch

from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="*", default=MODELS)
ap.add_argument("--train", nargs="*", default=["real", "sketch"])
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--n_boot", type=int, default=1000)
args = ap.parse_args()
PRED = WORK / "preds"
PRED.mkdir(exist_ok=True)
SEEDS = list(range(args.seeds))


def run_probes(name, train_dom):
    """Train the seeds (or load them) and return top-5 predictions per seed per test domain."""
    f = PRED / f"{name}_{train_dom}.npz"
    if f.exists():
        z = np.load(f)
        if int(z["n_seeds"]) >= len(SEEDS):
            return {d: z[f"top5_{d}"][: len(SEEDS)] for d in DOMAINS}, {d: z[f"y_{d}"] for d in DOMAINS}, float(z["wd"])
    t0 = time.time()
    X, y = load_feats(name, f"{train_dom}_train")
    mu, sd = standardize(X)
    X = (X - mu) / sd
    wd, _ = tune_wd(X, y)
    tests = {d: load_feats(name, f"{d}_test") for d in DOMAINS}
    top5 = {d: [] for d in DOMAINS}
    for s in SEEDS:
        W = train_probe(X, y, wd, seed=s)
        for d, (Xt, yt) in tests.items():
            top5[d].append(predict(W, (Xt - mu) / sd, 5).cpu().numpy().astype(np.int16))
    top5 = {d: np.stack(v) for d, v in top5.items()}
    ys = {d: tests[d][1].cpu().numpy() for d in DOMAINS}
    np.savez(f, wd=wd, n_seeds=len(SEEDS), **{f"top5_{d}": top5[d] for d in DOMAINS}, **{f"y_{d}": ys[d] for d in DOMAINS})
    print(f"{name:20s} {train_dom}-trained  wd={wd}  {len(SEEDS)} seeds  {time.time()-t0:.0f} s", flush=True)
    del X, tests
    torch.cuda.empty_cache()
    return top5, ys, wd


# fixed bootstrap resamples per test domain (shared by all models -> paired intervals)
def boot_idx(n, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, (args.n_boot, n))


rows, per_class, boot = [], {}, {}
IDX = {}
for train_dom in args.train:
    for name in args.models:
        top5, ys, wd = run_probes(name, train_dom)
        row = {"model": name, "train": train_dom, "weight_decay": wd, "n_seeds": len(SEEDS)}
        for d in DOMAINS:
            y = ys[d]
            if d not in IDX:
                IDX[d] = boot_idx(len(y), seed=DOMAINS.index(d))
            c1 = (top5[d][:, :, 0] == y[None]).astype(np.float64)            # [seeds, n]
            c5 = (top5[d] == y[None, :, None]).any(2).astype(np.float64)
            top1_s, top5_s = c1.mean(1), c5.mean(1)
            bal_s = np.array([balanced_accuracy(c, y) for c in c1])
            cbar = c1.mean(0)                                                  # per-image, averaged over seeds
            pcs = per_class_mean(cbar, y)
            b_top1 = np.array([cbar[ii].mean() for ii in IDX[d]])
            b_bal = np.array([per_class_mean(cbar[ii], y[ii]).mean() for ii in IDX[d]])
            boot[(name, train_dom, d)] = b_top1
            row.update({
                f"{d}_top1": top1_s.mean(), f"{d}_top1_std": top1_s.std(ddof=1) if len(SEEDS) > 1 else 0.0,
                f"{d}_top1_lo": np.percentile(b_top1, 2.5), f"{d}_top1_hi": np.percentile(b_top1, 97.5),
                f"{d}_top5": top5_s.mean(), f"{d}_top5_std": top5_s.std(ddof=1) if len(SEEDS) > 1 else 0.0,
                f"{d}_bal": bal_s.mean(), f"{d}_bal_std": bal_s.std(ddof=1) if len(SEEDS) > 1 else 0.0,
                f"{d}_bal_lo": np.percentile(b_bal, 2.5), f"{d}_bal_hi": np.percentile(b_bal, 97.5),
            })
            per_class[f"{name}|{train_dom}|{d}"] = pcs
        row["clipart_vs_real"] = row["clipart_top1"] / row["real_top1"]
        row["sketch_vs_real"] = row["sketch_top1"] / row["real_top1"]
        rows.append(row)
        print(f"  {name:20s} {train_dom:6s} " + "  ".join(
            f"{d} {100*row[f'{d}_top1']:.1f}+-{100*row[f'{d}_top1_std']:.1f} [{100*row[f'{d}_top1_lo']:.1f},{100*row[f'{d}_top1_hi']:.1f}] bal {100*row[f'{d}_bal']:.1f}"
            for d in DOMAINS), flush=True)

res = pd.DataFrame(rows)
tag = "" if args.models == MODELS else "_" + "_".join(sorted(set(args.models)))[:60]
# merge into one results file (rows keyed by model + train) so repeated calls accumulate
out = WORK / "results_probe_stats.csv"
if out.exists():
    old = pd.read_csv(out)
    old = old[~old.set_index(["model", "train"]).index.isin(res.set_index(["model", "train"]).index)]
    res = pd.concat([old, res], ignore_index=True)
res.to_csv(out, index=False)

pc = pd.DataFrame(per_class, index=class_names())
pc.index.name = "class"
out_pc = WORK / "results_probe_per_class.csv"
if out_pc.exists():
    old = pd.read_csv(out_pc, index_col="class")
    old = old.drop(columns=[c for c in old.columns if c in pc.columns])
    pc = pd.concat([old, pc], axis=1)
pc.to_csv(out_pc)

# paired bootstrap for every pair of models (same training domain, same test domain)
pairs = []
for train_dom in args.train:
    for d in DOMAINS:
        for a, b in itertools.combinations(args.models, 2):
            ka, kb = (a, train_dom, d), (b, train_dom, d)
            if ka in boot and kb in boot:
                diff = boot[ka] - boot[kb]
                ra = res[(res.model == a) & (res.train == train_dom)].iloc[0]
                rb = res[(res.model == b) & (res.train == train_dom)].iloc[0]
                pairs.append({"train": train_dom, "test": d, "model_a": a, "model_b": b,
                              "diff": ra[f"{d}_top1"] - rb[f"{d}_top1"],
                              "diff_lo": np.percentile(diff, 2.5), "diff_hi": np.percentile(diff, 97.5),
                              "significant": (np.percentile(diff, 2.5) > 0) or (np.percentile(diff, 97.5) < 0)})
pw = pd.DataFrame(pairs)
out_pw = WORK / "results_probe_pairwise.csv"
if out_pw.exists():
    old = pd.read_csv(out_pw)
    key = ["train", "test", "model_a", "model_b"]
    old = old[~old.set_index(key).index.isin(pw.set_index(key).index)]
    pw = pd.concat([old, pw], ignore_index=True)
pw.to_csv(out_pw, index=False)
print(f"\nsaved {out.name}, {out_pc.name}, {out_pw.name}")
