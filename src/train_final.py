"""Final system: train on the WHOLE training file, predict the test file, write the submission.

The final system is `main` with 5 epochs, averaged over several seeds (ensemble).

Usage:
    python src/train_final.py --test data/en-nn-test.tsv   # train, predict the test file, write the submission
    python src/train_final.py --seeds 42                   # no test file: only train and save the weights
                                                           # (used for src/predict.py and the cloud demo)
Needs the columns ContextID, Compound, Mod, Head, Context in both files (labels only in train).
"""
import argparse
import os
import zipfile

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, set_seed

from data import load_data
from text_utils import mark_compound
from train_main import MARKERS, train_fold

parser = argparse.ArgumentParser()
parser.add_argument("--train", default="data/en-nn-train.tsv")
parser.add_argument("--test", default=None, help="test file; if omitted, only the weights are trained and saved")
parser.add_argument("--model", default="microsoft/deberta-v3-base")
parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--out", default="submission")
parser.add_argument("--models-dir", default="models", help="where the trained weights are saved")
parser.add_argument("--no-save", action="store_true", help="do not save the model weights")
cli = parser.parse_args()

# Same settings as train_main.py (fields read by train_fold)
args = argparse.Namespace(model=cli.model, epochs=cli.epochs, batch_size=16, lr=2e-5, max_length=256,
                          split=False, grouped=False, rank_weight=0.0, aux_std=False, aux_weight=0.5)

device = "cuda" if torch.cuda.is_available() else "cpu"
train = load_data(cli.train)
test = load_data(cli.test) if cli.test else None
checks = [("train", train, ["ContextID", "Compound", "Mod", "Head", "Context", "ModAvg", "HeadAvg"])]
if test is not None:
    checks.append(("test", test, ["ContextID", "Compound", "Mod", "Head", "Context"]))
elif cli.no_save:
    raise SystemExit("Nothing to do: no --test file and --no-save.")
for name, frame, cols in checks:
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise SystemExit(f"{name} file is missing columns: {missing} (found {list(frame.columns)})")

tokenizer = AutoTokenizer.from_pretrained(args.model)
tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})


def make_rows(frame, labelled):
    rows = []
    for r in frame.itertuples():
        labels = [r.ModAvg, r.HeadAvg] if labelled else [0.0, 0.0]
        stds = [getattr(r, "ModStd", 0.0), getattr(r, "HeadStd", 0.0)] if labelled else [0.0, 0.0]
        rows.append({"text": mark_compound(r.Mod, r.Head, r.Context, *MARKERS), "alone": f"{MARKERS[0]} {r.Compound} {MARKERS[1]}",
                     "compound": r.Compound, "labels": labels, "base_labels": labels, "group": 0, "stds": stds})
    return rows


rows = make_rows(train, True) + (make_rows(test, False) if test is not None else [])
train_idx = np.arange(len(train))
# Without a test file one training row is predicted and ignored (train_fold needs a validation set)
test_idx = np.arange(len(train), len(rows)) if test is not None else train_idx[:1]

os.makedirs(cli.out, exist_ok=True)
all_preds = []
for seed in cli.seeds:
    print(f"seed {seed} ({device})", flush=True)
    set_seed(seed)
    save_dir = None if cli.no_save else os.path.join(cli.models_dir, f"seed{seed}")
    pred = train_fold(args, tokenizer, rows, train_idx, test_idx, device, save_dir)
    if test is None:
        continue
    all_preds.append(pred)
    out = test[["ContextID", "Compound"]].copy()
    out["ModPred"], out["HeadPred"] = pred[:, 0], pred[:, 1]
    out.to_csv(os.path.join(cli.out, f"test_predictions_seed{seed}.tsv"), sep="\t", index=False)

if test is None:
    print(f"trained {len(cli.seeds)} model(s); weights saved in {cli.models_dir}/")
    raise SystemExit(0)
ensemble = np.clip(np.mean(all_preds, axis=0), 0, 5)
submission = pd.DataFrame({"ContextID": test["ContextID"], "Mod": ensemble[:, 0].round(4), "Head": ensemble[:, 1].round(4)})
path = os.path.join(cli.out, "en-nn-pred.tsv")
submission.to_csv(path, sep="\t", index=False, header=False)
with zipfile.ZipFile(os.path.join(cli.out, "submission.zip"), "w") as z:
    z.write(path, "en-nn-pred.tsv")
print(f"wrote {path} ({len(submission)} rows) and {cli.out}/submission.zip")
