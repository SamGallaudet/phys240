#!/bin/bash
# Reproduce every number and figure in results/ from scratch.
#
# Prerequisite: run notebooks/test_models.ipynb top to bottom first (with QUICK = False). It downloads
# DomainNet real/clipart/sketch and the checkpoints, extracts the frozen features of the 8 main models
# into $DOMAIN_GEN_WORK/feats/, and writes results_notebook.csv, results_sketchprobe.csv and
# results_stages.csv. Everything below reads those cached features. Steps that find their outputs
# already present skip the work, so the script can be rerun after an interruption.
set -euo pipefail
export DOMAIN_GEN_WORK="${DOMAIN_GEN_WORK:-$HOME/domain_gen}"
cd "$(dirname "$0")/scripts"

echo "== plain ResNet family (18/34/101/152) features";    python extract_resnets.py
echo "== probes, 3 seeds, bootstrap CIs (8 main models)";   python probe_stats.py
echo "== probes for the ResNet baseline family";            python probe_stats.py --models tv_resnet18 tv_resnet34 tv_resnet101 tv_resnet152 --train real
echo "== per-stage probes (skips if the notebook did it)";  python stage_probe.py
echo "== CLIP zero-shot";                                   python zeroshot_clip.py
echo "== CKA, class-mean alignment, domain classifier";     python feature_analysis.py
echo "== few-shot sketches";                                python fewshot_sketch.py
echo "== figures and tables"
python plot_stages.py
python plot_on_the_line.py
python plot_probe_stats.py
python make_tables.py
echo "ALL DONE: results are in $DOMAIN_GEN_WORK (results_*.csv, results_*.png, RESULTS.md)"
