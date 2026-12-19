"""Ensemble check and error analysis for the main system.

Usage: python src/error_analysis.py DATA PRED_SEED_1 [PRED_SEED_2 ...]
Predictions are the *_predictions.tsv files written by train_main.py (held-out folds).
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from data import load_data
from metrics import evaluate

COLS = {"ModAvg": "ModPred", "HeadAvg": "HeadPred"}

df = load_data(sys.argv[1])
runs = [pd.read_csv(p, sep="\t").set_index("ContextID").loc[df["ContextID"]] for p in sys.argv[2:]]


def scores(pred_col, values):
    r = evaluate(df["Compound"], df[pred_col], values)
    return " | ".join(f"{k} {v:.3f}" for k, v in r.items())


print("== single seeds vs ensemble (mean of seeds) ==")
for gold, pred in COLS.items():
    for i, run in enumerate(runs):
        print(f"{gold} seed#{i}: ", scores(gold, run[pred].to_numpy()))
    ens = np.mean([r[pred].to_numpy() for r in runs], axis=0)
    print(f"{gold} ENSEMBLE:", scores(gold, ens))
    df[f"{gold}_ens"] = ens

df["ModErr"] = df["ModAvg_ens"] - df["ModAvg"]
df["HeadErr"] = df["HeadAvg_ens"] - df["HeadAvg"]

print("\n== where does the Spearman come from? ==")
for gold in COLS:
    by_c = df.groupby("Compound")[[gold, f"{gold}_ens"]].mean()
    between = spearmanr(by_c[gold], by_c[f"{gold}_ens"]).correlation
    centered_g = df[gold] - df.groupby("Compound")[gold].transform("mean")
    centered_p = df[f"{gold}_ens"] - df.groupby("Compound")[f"{gold}_ens"].transform("mean")
    within = spearmanr(centered_g, centered_p).correlation
    print(f"{gold}: compound-level (between) rho {between:.3f} | within-compound (context only) rho {within:.3f}")

print("\n== error by gold range (ensemble) ==")
for gold, err in [("ModAvg", "ModErr"), ("HeadAvg", "HeadErr")]:
    bins = pd.cut(df[gold], [-0.01, 1, 2, 3, 4, 5.01], labels=["0-1", "1-2", "2-3", "3-4", "4-5"])
    t = df.groupby(bins, observed=True)[err].agg(n="size", bias="mean", rmse=lambda x: np.sqrt((x ** 2).mean()))
    print(gold); print(t.round(3).to_string())

print("\n== Mod vs Head: RMSE ==")
print("Mod", round(float(np.sqrt((df.ModErr ** 2).mean())), 3), "| Head", round(float(np.sqrt((df.HeadErr ** 2).mean())), 3))

print("\n== does rater disagreement predict error? (Spearman |error| vs gold std) ==")
print("Mod ", round(spearmanr(df.ModErr.abs(), df.ModStd).correlation, 3), "| Head", round(spearmanr(df.HeadErr.abs(), df.HeadStd).correlation, 3))

print("\n== worst compounds (mean absolute error over their sentences) ==")
for gold, err in [("ModAvg", "ModErr"), ("HeadAvg", "HeadErr")]:
    g = df.groupby("Compound").agg(n=(err, "size"), gold=(gold, "mean"), pred=(f"{gold}_ens", "mean"), mae=(err, lambda x: x.abs().mean()))
    print(gold); print(g.sort_values("mae", ascending=False).head(10).round(2).to_string())

print("\n== worst single sentences ==")
for gold, err in [("ModAvg", "ModErr"), ("HeadAvg", "HeadErr")]:
    print(gold)
    for _, r in df.reindex(df[err].abs().sort_values(ascending=False).index).head(6).iterrows():
        print(f"  [{r.Compound}] gold {r[gold]:.1f} pred {r[gold + '_ens']:.1f} | {r.Context[:140]}")
