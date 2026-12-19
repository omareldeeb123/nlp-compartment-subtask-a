"""Build deploy/fallback.json, the table used when the model cannot answer.

Usage (repository root):  python deploy/build_fallback.py [data/en-nn-train.tsv]
It also prints the cross-validated quality of the fallback for unseen compounds, with the same
folds and metrics as every other system in this repository.
"""
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data import get_folds, load_data  # noqa: E402
from metrics import evaluate  # noqa: E402

warnings.filterwarnings("ignore", message="An input array is constant")
df = load_data(sys.argv[1] if len(sys.argv) > 1 else "data/en-nn-train.tsv")


def tables(frame):
    return (frame.groupby("Mod").ModAvg.mean(), frame.groupby("Head").HeadAvg.mean(),
            [frame.ModAvg.mean(), frame.HeadAvg.mean()])


pred = np.zeros((len(df), 2))
for train_idx, valid_idx in get_folds(df):
    mod, head, mean = tables(df.iloc[train_idx])
    valid = df.iloc[valid_idx]
    pred[valid_idx, 0] = [mod.get(w, mean[0]) for w in valid.Mod]
    pred[valid_idx, 1] = [head.get(w, mean[1]) for w in valid.Head]
for i, col in enumerate(["ModAvg", "HeadAvg"]):
    scores = evaluate(df.Compound, df[col], pred[:, i])
    print(col, "unseen compounds:", {k: round(float(v), 3) for k, v in scores.items() if k != "variance_corr"})

mod, head, mean = tables(df)
by_compound = df.groupby("Compound")[["ModAvg", "HeadAvg"]].mean()
table = {
    "mean": [round(v, 3) for v in mean],
    "modifier": {k: round(v, 3) for k, v in mod.items()},
    "head": {k: round(v, 3) for k, v in head.items()},
    "compound": {k.lower(): [round(r.ModAvg, 3), round(r.HeadAvg, 3)] for k, r in by_compound.iterrows()},
}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fallback.json")
with open(out, "w") as f:
    json.dump(table, f, separators=(",", ":"), sort_keys=True)
print(f"wrote {out}: {len(table['compound'])} compounds, {len(table['modifier'])} modifiers, {len(table['head'])} heads")
