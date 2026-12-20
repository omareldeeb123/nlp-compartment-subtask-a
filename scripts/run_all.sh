#!/usr/bin/env bash
# Reproduce every number reported in the paper (needs data/en-nn-train.tsv and a GPU).
set -euo pipefail

python src/explore.py data/en-nn-train.tsv
python src/baseline_tfidf.py data/en-nn-train.tsv
python src/baseline_similarity.py data/en-nn-train.tsv
for seed in 42 43 44; do
    python src/run_ablations.py "$seed"
    python src/run_improvements.py "$seed" --only tune_ep5 aux_std roberta_base
done
python src/run_improvements.py 42 --only tune_lr3e5
python src/summarize.py results
python src/error_analysis.py data/en-nn-train.tsv \
    results/tune_ep5_seed42_folds5_ep5_predictions.tsv \
    results/tune_ep5_seed43_folds5_ep5_predictions.tsv \
    results/tune_ep5_seed44_folds5_ep5_predictions.tsv
