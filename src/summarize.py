"""Aggregate finished 5-fold runs into a mean / standard deviation table over seeds.

Usage: python src/summarize.py [RESULTS_DIR]
"""
import glob
import json
import os
import re
import sys

import pandas as pd

ORDER = ["no_context", "main", "grouped", "rank", "split", "full", "tune_ep5", "tune_lr3e5", "aux_std", "roberta_base"]
METRICS = ["spearman", "variance_corr", "rmse"]

results_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
rows = []
for path in glob.glob(os.path.join(results_dir, "*_seed*_folds5_ep*.json")):
    match = re.match(r"(.+)_seed(\d+)_folds5_ep\d+\.json", os.path.basename(path))
    run, seed = match.group(1), int(match.group(2))
    for target, scores in json.load(open(path))["scores"].items():
        rows.append({"run": run, "seed": seed, "target": target, **scores})

if not rows:
    sys.exit(f"No finished runs found in {results_dir}/")

df = pd.DataFrame(rows)
summary = []
for (run, target), group in df.groupby(["run", "target"]):
    row = {"run": run, "target": target, "n_seeds": len(group)}
    for metric in METRICS:
        row[f"{metric}_mean"] = round(group[metric].mean(), 3)
        row[f"{metric}_std"] = round(group[metric].std(), 3)
    summary.append(row)

table = pd.DataFrame(summary)
table["order"] = table["run"].map(lambda r: ORDER.index(r) if r in ORDER else len(ORDER))
table = table.sort_values(["order", "run", "target"]).drop(columns="order")
print(table.to_string(index=False))
table.to_csv(os.path.join(results_dir, "summary_seeds.csv"), index=False)
