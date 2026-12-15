# Photo-to-sketch transfer of frozen ResNet-50 features on DomainNet

Code and results for the report. Eight pretrained ResNet-50 backbones are frozen, a linear probe is
trained on DomainNet **real** (photos) and the same probe is tested on **real**, **clipart** and
**sketch**. Follow-up analyses look at sketch-trained probes, every ResNet stage, CLIP zero-shot
classification, "accuracy on the line" effective robustness, feature similarity (CKA), photo-sketch
class-mean alignment, a domain classifier, and few-shot sketch supervision.

Models: ImageNet-supervised ResNet-50, DeepAugment+AugMix, Stylized-ImageNet (SIN), SIN+IN, MoCo v2,
DINO, and OpenAI CLIP RN50 (probed from the 2048-d average-pooled layer and from its own 1024-d
attention-pooled embedding). Plain supervised ResNet-18/34/101/152 form the baseline family for the
accuracy-on-the-line fit.

All final numbers, with seed standard deviations and 95% bootstrap intervals, are in
[`results/RESULTS.md`](results/RESULTS.md).

## Layout

```
notebooks/
  test_models.ipynb        main pipeline: downloads DomainNet + checkpoints, extracts features,
                           photo-trained and sketch-trained probes, per-stage probes (sections 1-12)
  test_models_run.ipynb    the same notebook with the outputs of the full run kept
scripts/
  common.py                shared: paths, model names/colours, feature loading, the linear probe,
                           weight-decay tuning, metrics, bootstrap CIs
  extract_resnets.py       features of torchvision ResNet-18/34/101/152 (baseline family)
  probe_stats.py           probes with 3 seeds, top-1/top-5/class-balanced accuracy, paired bootstrap
  stage_probe.py           probe at every ResNet-50 stage (standalone version of notebook section 12)
  zeroshot_clip.py         CLIP zero-shot with photo / 80-template / domain-specific prompts
  feature_analysis.py      linear CKA between models, photo-sketch class-mean alignment, domain classifier
  fewshot_sketch.py        photo probe + k sketches per class
  plot_stages.py           figure: transfer by depth
  plot_on_the_line.py      figure + CSV: accuracy on the line, effective robustness, per-class transfer
  plot_probe_stats.py      figure: probe accuracies with error bars
  make_tables.py           writes RESULTS.md from the CSVs
results/                   every results_*.csv and results_*.png plus RESULTS.md, as used in the report
logs/                      stdout of the script runs behind the results
run_all.sh                 runs the scripts in dependency order after the notebook
requirements.txt           package versions used
```

## What each result file is

| file | produced by | content |
|---|---|---|
| `results_notebook.csv/.png` | notebook §9-10 | photo-trained probe, single seed, 8 models |
| `results_sketchprobe.csv/.png` | notebook §11 | sketch-trained probe, single seed |
| `results_stages.csv/.png` | notebook §12 or `stage_probe.py`, `plot_stages.py` | probe at stages 1-4 |
| `results_zeroshot*.csv/.png` | `zeroshot_clip.py` | CLIP zero-shot, three prompt sets, per-class accuracy |
| `results_probe_stats.csv/.png` | `probe_stats.py`, `plot_probe_stats.py` | 3-seed probes, both training domains, 13 models, bootstrap CIs |
| `results_probe_per_class.csv` | `probe_stats.py` | per-class recall for every model / train / test domain |
| `results_probe_pairwise.csv` | `probe_stats.py` | paired-bootstrap differences between models |
| `results_on_the_line*.png`, `results_effective_robustness.csv`, `results_per_class_transfer.csv` | `plot_on_the_line.py` | accuracy on the line and residuals |
| `results_cka_real.csv`, `results_cka_sketch.csv`, `results_alignment*.csv`, `results_domain_classifier.csv`, `results_features.png` | `feature_analysis.py` | feature comparisons |
| `results_fewshot.csv/.png` | `fewshot_sketch.py` | photo probe + k sketches per class |
| `results_*_quick.*` | notebook with `QUICK = True` | pipeline check on a subset; not used in the report |

## Reproducing

Hardware used: one NVIDIA GPU (the full runs took roughly 15-40 min per model for feature extraction),
about 25 GB of free disk for DomainNet and features.

1. `pip install -r requirements.txt`
2. Open `notebooks/test_models.ipynb`, set `WORK` in section 2 if `~/domain_gen` is not where you want
   ~25 GB of data, and run it top to bottom with `QUICK = False`. It downloads DomainNet (real, clipart,
   sketch; cleaned version from the official site) and the SIN / SIN+IN / MoCo v2 / DeepAugment+AugMix
   checkpoints, extracts features once per model and split, and runs the probes of sections 9-12.
3. `DOMAIN_GEN_WORK=~/domain_gen ./run_all.sh` for everything else. Each script can also be run on its
   own from `scripts/`; the docstring at the top of each one says what it needs and writes.

Outputs land in the work directory. The copies in `results/` are from the runs reported.

## Method details shared by every probe

Features are the global-average-pooled output of the backbone (2048-d; 1024-d for CLIP attention pooling),
standardised with the training split's mean and standard deviation. The probe is one linear layer trained
for 60 epochs with AdamW (lr 1e-3, batch 1024, cosine schedule). Weight decay is chosen from
{0, 1e-4, 1e-3, 1e-2, 0.1, 0.3, 1, 3, 10} on a held-out tenth of the *training* domain only, so no test
domain is ever used for model selection. Bootstrap intervals resample test images (1000 draws) with the
same resamples for every model, which makes between-model differences paired.

## Data and checkpoints not in this repo

DomainNet (Peng et al., 2019) is downloaded by the notebook from `csr.bu.edu/ftp/visda/2019/multi-source`.
Checkpoints: SIN and SIN+IN from Geirhos et al.'s texture-vs-shape repository, MoCo v2 (800 ep) from
FAIR, DeepAugment+AugMix from Hendrycks et al.'s Google Drive, DINO via `torch.hub`, CLIP RN50 via
`open_clip`. The supervised ResNets are torchvision's `IMAGENET1K_V1` weights.
