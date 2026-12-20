"""Predict the modifier and head scores for new sentences with the trained final system.

Usage (one sentence):
    python src/predict.py --compound "flea market" --sentence "We bought a lamp at the flea market."
Usage (a tsv file with the columns Compound and Context, writes the predictions to --out):
    python src/predict.py --file input.tsv --out predictions.tsv

Needs the weights written by `python src/train_final.py --seeds 42` (models/seed42/model.pt).
With several --seeds the predictions are averaged.

From Python (for example inside a web API) load the models once and call predict many times:
    predictor = Predictor(["models/seed42/model.pt"])
    predictor.predict([("flea market", "We bought a lamp at the flea market.")])
"""
import argparse
import re

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from text_utils import mark_compound
from train_main import MARKERS, CompositionalityModel, make_collate, to_device

BASE_MODEL = "microsoft/deberta-v3-base"


class Predictor:
    def __init__(self, weight_files, base_model=BASE_MODEL, max_length=256, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})
        self.collate = make_collate(self.tokenizer, max_length, split=False)
        self.models = []
        for path in weight_files:
            model = CompositionalityModel(base_model, len(self.tokenizer))
            model.load_state_dict(torch.load(path, map_location="cpu"))
            self.models.append(model.to(self.device).eval())

    @torch.no_grad()
    def predict(self, pairs, batch_size=32):
        """pairs: list of (compound, sentence). Returns an array (n, 2) = [modifier, head], in 0..5."""
        rows = []
        for compound, sentence in pairs:
            parts = re.split(r"[\s\-]+", compound.strip())
            if len(parts) != 2 or not all(parts):
                raise ValueError(f"expected a two-word compound, got {compound!r}")
            rows.append({"text": mark_compound(parts[0], parts[1], sentence, *MARKERS),
                         "alone": None, "compound": compound, "labels": [0.0, 0.0],
                         "base_labels": [0.0, 0.0], "stds": [0.0, 0.0], "group": 0})
        outputs = []
        for i in range(0, len(rows), batch_size):
            batch = to_device(self.collate(rows[i:i + batch_size]), self.device)
            preds = [model(batch["sentence"])[0].clamp(0, 5).cpu().numpy() for model in self.models]
            outputs.append(np.mean(preds, axis=0))
        return np.concatenate(outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="+", default=["models/seed42/model.pt"])
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--compound")
    parser.add_argument("--sentence")
    parser.add_argument("--file")
    parser.add_argument("--out", default="predictions.tsv")
    cli = parser.parse_args()

    predictor = Predictor(cli.weights, cli.model)
    if cli.file:
        frame = pd.read_csv(cli.file, sep="\t")
        scores = predictor.predict(list(zip(frame["Compound"], frame["Context"])))
        frame["ModPred"], frame["HeadPred"] = scores[:, 0].round(4), scores[:, 1].round(4)
        frame.to_csv(cli.out, sep="\t", index=False)
        print(f"wrote {cli.out} ({len(frame)} rows)")
    elif cli.compound and cli.sentence:
        mod, head = predictor.predict([(cli.compound, cli.sentence)])[0]
        print(f"modifier: {mod:.2f}   head: {head:.2f}   (0 = non-literal, 5 = fully literal)")
    else:
        parser.error("give --compound and --sentence, or --file")
