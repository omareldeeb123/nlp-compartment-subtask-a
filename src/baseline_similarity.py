import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from transformers import AutoModel, AutoTokenizer

from data import get_folds, load_data
from metrics import evaluate
from text_utils import find_compound

MODEL = "bert-base-uncased"
device = "cuda" if torch.cuda.is_available() else "cpu"


def embed(text, span=None):
    """Mean of the token vectors inside span (all real tokens if span is None)."""
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=512,
                    return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    with torch.no_grad():
        hidden = model(**enc.to(device)).last_hidden_state[0]
    real = [i for i, (s, e) in enumerate(offsets) if e > s]
    keep = real
    if span:
        inside = [i for i in real if offsets[i][0] < span[1] and offsets[i][1] > span[0]]
        keep = inside or real
    return hidden[keep].mean(dim=0)


df = load_data(sys.argv[1] if len(sys.argv) > 1 else "data/en-nn-train.tsv")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL).to(device).eval()

spans = [find_compound(r.Mod, r.Head, r.Context) for r in df.itertuples()]
print("device:", device, "| compounds found:", sum(s is not None for s in spans), "/", len(df))

word_vectors = {w: embed(w) for w in set(df["Mod"]) | set(df["Head"])}
sims = {"ModAvg": [], "HeadAvg": []}
for row, span in zip(df.itertuples(), spans):
    compound_vector = embed(row.Context, span)
    for col, word in [("ModAvg", row.Mod), ("HeadAvg", row.Head)]:
        sims[col].append(torch.cosine_similarity(compound_vector, word_vectors[word], dim=0).item())

results = {}
for col in ["ModAvg", "HeadAvg"]:
    x = np.array(sims[col]).reshape(-1, 1)
    pred = np.zeros(len(df))
    for train_idx, valid_idx in get_folds(df):
        reg = LinearRegression().fit(x[train_idx], df[col].iloc[train_idx])
        pred[valid_idx] = np.clip(reg.predict(x[valid_idx]), 0, 5)
    results[col] = {k: round(float(v), 3) for k, v in evaluate(df["Compound"], df[col], pred).items()}
    print(col, results[col])

os.makedirs("results", exist_ok=True)
with open("results/baseline_similarity.json", "w") as f:
    json.dump(results, f, indent=2)
