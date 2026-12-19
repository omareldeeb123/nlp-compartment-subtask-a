import json
import os
import sys

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from data import get_folds, load_data
from metrics import evaluate

df = load_data(sys.argv[1] if len(sys.argv) > 1 else "data/en-nn-train.tsv")
results = {}

for col in ["ModAvg", "HeadAvg"]:
    pred = np.zeros(len(df))
    for train_idx, valid_idx in get_folds(df):
        features = ColumnTransformer([
            ("context", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "Context"),
            ("compound", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)), "Compound"),
        ])
        model = make_pipeline(features, Ridge(alpha=1.0))
        model.fit(df.iloc[train_idx], df[col].iloc[train_idx])
        pred[valid_idx] = np.clip(model.predict(df.iloc[valid_idx]), 0, 5)
    results[col] = {k: round(float(v), 3) for k, v in evaluate(df["Compound"], df[col], pred).items()}
    print(col, results[col])

os.makedirs("results", exist_ok=True)
with open("results/baseline_tfidf.json", "w") as f:
    json.dump(results, f, indent=2)
