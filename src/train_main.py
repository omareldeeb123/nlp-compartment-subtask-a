import argparse
import json
import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from data import get_folds, load_data
from metrics import evaluate
from text_utils import mark_compound

MARKERS = ["[TGT]", "[/TGT]"]
COLS = ["ModAvg", "HeadAvg"]


class GroupedBatches(Sampler):
    """Batches made of small chunks of sentences that share a compound."""

    def __init__(self, compounds, batch_size, chunk=4):
        self.batch_size, self.chunk = batch_size, chunk
        self.groups = {}
        for i, compound in enumerate(compounds):
            self.groups.setdefault(compound, []).append(i)
        self.size = len(compounds)

    def __iter__(self):
        chunks = []
        for members in self.groups.values():
            order = [members[i] for i in torch.randperm(len(members)).tolist()]
            chunks += [order[i:i + self.chunk] for i in range(0, len(order), self.chunk)]
        batch = []
        for i in torch.randperm(len(chunks)).tolist():
            batch += chunks[i]
            if len(batch) >= self.batch_size:
                yield batch[:self.batch_size]
                batch = batch[self.batch_size:]
        if batch:
            yield batch

    def __len__(self):
        return (self.size + self.batch_size - 1) // self.batch_size


def ranking_loss(pred, gold, groups, margin=0.2, min_gap=0.3):
    """Penalise wrongly ordered pairs of sentences that contain the same compound."""
    gold_diff = gold.unsqueeze(1) - gold.unsqueeze(0)
    pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0)
    same = (groups.unsqueeze(1) == groups.unsqueeze(0)).unsqueeze(-1)
    pairs = same & (gold_diff > min_gap)
    if not pairs.any():
        return pred.sum() * 0
    return torch.relu(margin - pred_diff[pairs]).mean()


class CompositionalityModel(nn.Module):
    def __init__(self, name, vocab_size, split=False, aux=False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name).float()
        self.encoder.resize_token_embeddings(vocab_size)
        hidden = self.encoder.config.hidden_size
        # aux=True adds two extra outputs: predicted rater standard deviations (training signal only)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden * 2, 4 if aux else 2))
        self.split = split
        self.aux = aux
        if split:  # head = change caused by the sentence, base_head = usual score of the compound
            self.base_head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden * 2, 2))

    def encode(self, input_ids, attention_mask, span_mask):
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        weights = span_mask.unsqueeze(-1).float()
        span = (states * weights).sum(1) / weights.sum(1).clamp(min=1)
        return torch.cat([states[:, 0], span], dim=-1)

    def forward(self, sentence, alone=None):
        """Return (prediction, base, std_prediction); base / std_prediction are None when unused."""
        features = self.encode(*sentence)
        if not self.split:
            out = self.head(features)
            std = 3 * torch.sigmoid(out[:, 2:]) if self.aux else None
            return 5 * torch.sigmoid(out[:, :2]), None, std
        base = 5 * torch.sigmoid(self.base_head(self.encode(*alone)))
        return base + self.head(features), base, None


def make_collate(tokenizer, max_length, split):
    start_id, end_id = tokenizer.convert_tokens_to_ids(MARKERS)

    def encode(texts, pairs):
        texts = list(texts)
        while True:
            batch = tokenizer(texts, pairs, padding=True, truncation="only_first",
                              max_length=max_length, return_tensors="pt")
            token_ids = batch["input_ids"].tolist()
            cut = [i for i, ids in enumerate(token_ids) if end_id not in ids]
            if not cut:
                break
            # Rare: the text before the compound has so many tokens that truncation removed the
            # compound. Drop half of that text and tokenize again (never happens in the training file).
            for i in cut:
                left, rest = texts[i].split(MARKERS[0], 1)
                if not left:
                    raise ValueError("the marked compound does not fit into max_length tokens")
                texts[i] = left[len(left) // 2 + 1:] + MARKERS[0] + rest
        span_mask = torch.zeros_like(batch["input_ids"])
        for i, ids in enumerate(token_ids):
            start, end = ids.index(start_id), ids.index(end_id)
            span_mask[i, start + 1:end] = 1
        return [batch["input_ids"], batch["attention_mask"], span_mask]

    def collate(rows):
        compounds = [r["compound"] for r in rows]
        sentence = encode([r["text"] for r in rows], compounds)
        alone = encode([r["alone"] for r in rows], compounds) if split else None
        return {
            "sentence": sentence,
            "alone": alone,
            "labels": torch.tensor([r["labels"] for r in rows], dtype=torch.float),
            "base_labels": torch.tensor([r["base_labels"] for r in rows], dtype=torch.float),
            "stds": torch.tensor([r["stds"] for r in rows], dtype=torch.float),
            "groups": torch.tensor([r["group"] for r in rows]),
        }

    return collate


def to_device(batch, device):
    return {k: None if v is None else [x.to(device) for x in v] if isinstance(v, list)
            else v.to(device) for k, v in batch.items()}


def train_fold(args, tokenizer, rows, train_idx, valid_idx, device, save_dir=None):
    collate = make_collate(tokenizer, args.max_length, args.split)
    train_rows = [dict(rows[i]) for i in train_idx]
    # usual score of each compound, computed from the training part only
    labels = {}
    for r in train_rows:
        labels.setdefault(r["compound"], []).append(r["labels"])
    for r in train_rows:
        r["base_labels"] = np.mean(labels[r["compound"]], axis=0).tolist()
    if args.grouped:
        sampler = GroupedBatches([r["compound"] for r in train_rows], args.batch_size)
        train_loader = DataLoader(train_rows, batch_sampler=sampler, collate_fn=collate)
    else:
        train_loader = DataLoader(train_rows, batch_size=args.batch_size,
                                  shuffle=True, collate_fn=collate)
    valid_loader = DataLoader([rows[i] for i in valid_idx], batch_size=32, collate_fn=collate)

    model = CompositionalityModel(args.model, len(tokenizer), args.split, args.aux_std).to(device)
    heads = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.lr},
        {"params": heads, "lr": 1e-4},
    ], weight_decay=0.01)
    steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for batch in train_loader:
            batch = to_device(batch, device)
            pred, base, std = model(batch["sentence"], batch["alone"])
            loss = nn.functional.mse_loss(pred, batch["labels"])
            if std is not None:
                loss = loss + args.aux_weight * nn.functional.mse_loss(std, batch["stds"])
            if base is not None:
                loss = loss + nn.functional.mse_loss(base, batch["base_labels"])
            if args.rank_weight > 0:
                loss = loss + args.rank_weight * ranking_loss(pred, batch["labels"], batch["groups"])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()
        print(f"  epoch {epoch + 1}: train loss {total / len(train_loader):.3f}", flush=True)

    model.eval()
    outputs = []
    with torch.no_grad():
        for batch in valid_loader:
            batch = to_device(batch, device)
            pred, _, _ = model(batch["sentence"], batch["alone"])
            outputs.append(pred.clamp(0, 5).cpu().numpy())
    if save_dir:  # keep the trained weights (used by train_final.py)
        os.makedirs(save_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(save_dir, "model.pt"))
    return np.concatenate(outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="?", default="data/en-nn-train.tsv")
    parser.add_argument("--model", default="microsoft/deberta-v3-base")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-folds", type=int, default=5)
    parser.add_argument("--name", default="main", help="prefix of the result files")
    parser.add_argument("--no-context", action="store_true", help="show only the compound")
    parser.add_argument("--grouped", action="store_true", help="batches grouped by compound")
    parser.add_argument("--split", action="store_true", help="usual score + sentence change")
    parser.add_argument("--rank-weight", type=float, default=0.0)
    parser.add_argument("--aux-std", action="store_true", help="also learn the rater standard deviations")
    parser.add_argument("--aux-weight", type=float, default=0.5)
    args = parser.parse_args()
    if args.aux_std and args.split:
        parser.error("--aux-std cannot be combined with --split")
    if args.rank_weight > 0 and not args.grouped:
        parser.error("--rank-weight needs --grouped")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_data(args.data)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})
    group_ids = {c: i for i, c in enumerate(sorted(df["Compound"].unique()))}
    rows = []
    for r in df.itertuples():
        alone = f"{MARKERS[0]} {r.Compound} {MARKERS[1]}"
        text = alone if args.no_context else mark_compound(r.Mod, r.Head, r.Context, *MARKERS)
        labels = [r.ModAvg, r.HeadAvg]
        rows.append({"text": text, "alone": alone, "compound": r.Compound, "labels": labels,
                     "base_labels": labels, "group": group_ids[r.Compound],
                     "stds": [r.ModStd, r.HeadStd]})

    pred = np.full((len(df), 2), np.nan)
    for fold, (train_idx, valid_idx) in enumerate(get_folds(df)[:args.max_folds]):
        print(f"fold {fold} ({device})", flush=True)
        set_seed(args.seed)
        pred[valid_idx] = train_fold(args, tokenizer, rows, train_idx, valid_idx, device)

    done = ~np.isnan(pred[:, 0])
    if args.no_context:  # remove numerical noise: one compound must get exactly one score
        pred = np.round(pred, 3)
    results = {}
    for i, col in enumerate(COLS):
        scores = evaluate(df["Compound"][done], df[col][done], pred[done, i])
        results[col] = {k: round(float(v), 3) for k, v in scores.items()}
        print(col, results[col])

    os.makedirs("results", exist_ok=True)
    name = f"results/{args.name}_seed{args.seed}_folds{args.max_folds}_ep{args.epochs}"
    with open(name + ".json", "w") as f:
        json.dump({"args": vars(args), "scores": results}, f, indent=2)
    out = df.loc[done, ["ContextID", "Compound"]].copy()
    out["ModPred"], out["HeadPred"] = pred[done, 0], pred[done, 1]
    out.to_csv(name + "_predictions.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
