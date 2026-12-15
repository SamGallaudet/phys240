"""Collect every result into RESULTS.md (markdown tables)."""
import numpy as np
import pandas as pd

from common import *

P = lambda v: f"{100*v:.1f}"
out = []
stats = pd.read_csv(WORK / "results_probe_stats.csv")
pw = pd.read_csv(WORK / "results_probe_pairwise.csv")


def probe_table(train_dom, order, models):
    res = stats[stats.train == train_dom].set_index("model")
    models = [m for m in models if m in res.index]
    hdr = "| model | wd | " + " | ".join(f"{d} top-1 (95% CI) | {d} bal. | {d} top-5" for d in order) + " |"
    lines = [hdr, "|" + "---|" * (2 + 3 * len(order))]
    for m in models:
        r = res.loc[m]
        cells = [LABELS.get(m, m), f"{r.weight_decay:g}"]
        for d in order:
            cells += [f"{P(r[f'{d}_top1'])} ± {100*r[f'{d}_top1_std']:.2f} [{P(r[f'{d}_top1_lo'])}, {P(r[f'{d}_top1_hi'])}]",
                      f"{P(r[f'{d}_bal'])} [{P(r[f'{d}_bal_lo'])}, {P(r[f'{d}_bal_hi'])}]", P(r[f"{d}_top5"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


out.append("# DomainNet photo-to-sketch transfer: results with uncertainty\n")
out.append("All probes: linear classifier on frozen, standardised features; weight decay tuned on a held-out tenth of the "
           "training domain; 60 epochs AdamW, cosine schedule. Every number is the mean of 3 probe seeds; "
           "'± s' is the std over seeds (in points), '[lo, hi]' the 95% bootstrap interval over test images "
           "(1000 resamples, shared across models so model differences are paired). 'bal.' = class-balanced top-1 (mean per-class recall).\n")
out.append("## 1. Photo-trained probes (train: real_train, 120,906 images)\n")
out.append(probe_table("real", ["real", "clipart", "sketch"], MODELS))
if any(m in set(stats.model) for m in BASELINES if m != "tv_resnet50"):
    out.append("\nPlain ImageNet-supervised ResNet family (baseline for accuracy on the line):\n")
    out.append(probe_table("real", ["real", "clipart", "sketch"], BASELINES))
out.append("\n## 2. Sketch-trained probes (train: sketch_train, 48,212 images), tested on all three domains\n")
out.append(probe_table("sketch", ["sketch", "clipart", "real"], MODELS))

# sketch gain table
rr, ss = stats[stats.train == "real"].set_index("model"), stats[stats.train == "sketch"].set_index("model")
out.append("\n## 3. Sketch accuracy: photo-trained vs sketch-trained probe\n")
out.append("| model | sketch, photo-trained | sketch, sketch-trained | gain | clipart, sketch-trained | real, sketch-trained |\n|---|---|---|---|---|---|")
for m in MODELS:
    out.append(f"| {LABELS[m]} | {P(rr.loc[m,'sketch_top1'])} | {P(ss.loc[m,'sketch_top1'])} | +{100*(ss.loc[m,'sketch_top1']-rr.loc[m,'sketch_top1']):.1f} | {P(ss.loc[m,'clipart_top1'])} | {P(ss.loc[m,'real_top1'])} |")

# pairwise
out.append("\n## 4. Paired bootstrap for close comparisons on sketch (photo-trained probes)\n")
out.append("Difference in sketch top-1 (points) with its 95% paired-bootstrap interval; 'yes' if the interval excludes 0.\n")
out.append("| A | B | A − B | 95% CI | significant |\n|---|---|---|---|---|")
sub = pw[(pw.train == "real") & (pw.test == "sketch") & pw.model_a.isin(MODELS) & pw.model_b.isin(MODELS)].copy()
sub["absdiff"] = sub["diff"].abs()
for r in sub.sort_values("absdiff").itertuples():
    out.append(f"| {LABELS[r.model_a]} | {LABELS[r.model_b]} | {100*r.diff:+.1f} | [{100*r.diff_lo:+.1f}, {100*r.diff_hi:+.1f}] | {'yes' if r.significant else 'no'} |")

# stages
st = pd.read_csv(WORK / "results_stages.csv")
out.append("\n## 5. Probes at every ResNet-50 stage (photo-trained; single seed, from results_stages.csv)\n")
out.append("Top-1 on real / clipart / sketch, and sketch ÷ real.\n")
out.append("| model | " + " | ".join(f"stage {k} ({d}-d)" for k, d in zip([1, 2, 3, 4], [256, 512, 1024, 2048])) + " |\n|---|---|---|---|---|")
for m in st.model.unique():
    d = st[st.model == m].sort_values("stage")
    out.append(f"| {LABELS.get(m, m)} | " + " | ".join(f"{P(r.real_top1)} / {P(r.clipart_top1)} / {P(r.sketch_top1)} ({P(r.sketch_vs_real)}%)" for r in d.itertuples()) + " |")

# zero-shot
zs = pd.read_csv(WORK / "results_zeroshot.csv", index_col="model")
out.append("\n## 6. CLIP zero-shot (no classifier trained)\n")
out.append("| classifier | real | clipart | sketch | sketch ÷ real |\n|---|---|---|---|---|")
for m, r in zs.iterrows():
    out.append(f"| {LABELS.get(m, m)} | {P(r.real_top1)} | {P(r.clipart_top1)} | {P(r.sketch_top1)} | {P(r.sketch_vs_real)}% |")

# effective robustness
try:
    er = pd.read_csv(WORK / "results_effective_robustness.csv")
    out.append("\n## 7. Accuracy on the line: effective robustness\n")
    out.append("Baseline line fitted in logit space on the plain ResNet family's photo-trained probes. Effective robustness = observed sketch top-1 minus the line's prediction at the model's photo accuracy (points).\n")
    out.append("| model | probe | photo top-1 | sketch top-1 | predicted by line | effective robustness |\n|---|---|---|---|---|---|")
    for r in er.sort_values("effective_robustness_pts", ascending=False).itertuples():
        out.append(f"| {LABELS.get(r.model, r.model)} | {r.probe} | {P(r.real_top1)} | {P(r.sketch_top1)} | {P(r.sketch_predicted_by_line)} | {r.effective_robustness_pts:+.1f} |")
    tr = pd.read_csv(WORK / "results_per_class_transfer.csv", index_col="class")
    out.append("\nClasses that transfer worst / best relative to the per-class line (mean logit residual over the 8 models):\n")
    out.append("- worst: " + ", ".join(f"{c} ({100*tr.loc[c,'photo_acc_mean']:.0f}→{100*tr.loc[c,'sketch_acc_mean']:.0f})" for c in tr.index[:15]))
    out.append("- best: " + ", ".join(f"{c} ({100*tr.loc[c,'photo_acc_mean']:.0f}→{100*tr.loc[c,'sketch_acc_mean']:.0f})" for c in tr.index[::-1][:15]))
except FileNotFoundError:
    pass

# features
try:
    for d in ["real", "sketch"]:
        c = pd.read_csv(WORK / f"results_cka_{d}.csv", index_col=0).loc[MODELS, MODELS]
        out.append(f"\n## 8{'a' if d == 'real' else 'b'}. Linear CKA between models on {'photos' if d == 'real' else 'sketches'} (10,000 test images)\n")
        out.append("| | " + " | ".join(LABELS[m] for m in MODELS) + " |\n|---|" + "---|" * len(MODELS))
        for m in MODELS:
            out.append(f"| {LABELS[m]} | " + " | ".join(f"{c.loc[m, n]:.2f}" for n in MODELS) + " |")
    al = pd.read_csv(WORK / "results_alignment.csv").set_index("model")
    out.append("\n## 9. Photo-sketch alignment of class means (probe coordinates: standardised with real_train statistics)\n")
    out.append("cos(same) = mean over classes of cosine(mean sketch feature of class c, mean photo feature of class c); cos(other) = mean cosine to the other 344 photo class means; NCM = fraction of classes whose sketch mean is closest to its own photo mean.\n")
    out.append("| model | sketch cos(same) | sketch cos(other) | margin | sketch NCM acc | clipart cos(same) | clipart margin | clipart NCM acc |\n|---|---|---|---|---|---|---|---|")
    for m in [m for m in MODELS + BASELINES if m in al.index and (m in MODELS or m != 'tv_resnet50')]:
        r = al.loc[m]
        out.append(f"| {LABELS[m]} | {r.sketch_cos_same:.3f} | {r.sketch_cos_other:.3f} | {r.sketch_cos_margin:.3f} | {P(r.sketch_ncm_acc)} | {r.clipart_cos_same:.3f} | {r.clipart_cos_margin:.3f} | {P(r.clipart_ncm_acc)} |")
    dc = pd.read_csv(WORK / "results_domain_classifier.csv")
    out.append("\n## 10. Domain classifier: balanced accuracy (%) of a logistic-regression probe predicting the domain from the features\n")
    ns = sorted(dc.n_per_domain.unique())
    for other in ["sketch", "clipart"]:
        out.append(f"\nphoto vs {other}, trained on n images per domain:\n")
        out.append("| model | " + " | ".join(f"n={n}" for n in ns) + " |\n|---|" + "---|" * len(ns))
        for m in [m for m in MODELS + BASELINES if m in set(dc.model) and (m in MODELS or m != 'tv_resnet50')]:
            d = dc[(dc.model == m) & (dc.other_domain == other)].set_index("n_per_domain")
            out.append(f"| {LABELS[m]} | " + " | ".join(f"{P(d.loc[n,'bal_acc'])} ± {100*d.loc[n,'bal_acc_std']:.1f}" for n in ns) + " |")
except FileNotFoundError:
    pass

# few-shot
try:
    fs = pd.read_csv(WORK / "results_fewshot.csv")
    ks = list(fs.k_per_class.unique())
    out.append("\n## 11. Few-shot sketches: sketch top-1 (%) of a probe trained on all photos + k sketches per class (mean ± std over 3 draws)\n")
    out.append("| model | " + " | ".join(f"k={k}" for k in ks) + " | sketch-only probe |\n|---|" + "---|" * (len(ks) + 1))
    for m in MODELS:
        d = fs[fs.model == m].set_index("k_per_class")
        out.append(f"| {LABELS[m]} | " + " | ".join(f"{P(d.loc[k,'sketch_top1'])} ± {100*d.loc[k,'sketch_top1_std']:.1f}" for k in ks) + f" | {P(ss.loc[m,'sketch_top1'])} |")
except FileNotFoundError:
    pass

(WORK / "RESULTS.md").write_text("\n".join(out) + "\n")
print("wrote RESULTS.md")
