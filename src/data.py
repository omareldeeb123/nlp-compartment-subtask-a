import numpy as np
import pandas as pd


def load_data(path):
    return pd.read_csv(path, sep="\t")


def get_folds(df, n_splits=5):
    """Compound-level folds that are identical on every machine and library version."""
    counts = df["Compound"].value_counts()
    ordered = sorted(counts.index, key=lambda c: (-counts[c], c))
    sizes = [0] * n_splits
    fold_of = {}
    for compound in ordered:
        smallest = sizes.index(min(sizes))
        fold_of[compound] = smallest
        sizes[smallest] += counts[compound]
    folds = df["Compound"].map(fold_of).to_numpy()
    return [(np.where(folds != i)[0], np.where(folds == i)[0]) for i in range(n_splits)]
