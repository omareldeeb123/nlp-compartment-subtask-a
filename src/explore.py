import sys
import warnings

from data import get_folds, load_data
from metrics import evaluate

warnings.filterwarnings("ignore", message="An input array is constant")

df = load_data(sys.argv[1] if len(sys.argv) > 1 else "data/en-nn-train.tsv")
print("rows, columns:", df.shape)
print(list(df.columns))
print("unique compounds:", df.Compound.nunique())
print("missing values:", int(df.isna().sum().sum()), "| duplicate IDs:", int(df.ContextID.duplicated().sum()))
print("sentences per compound:\n", df.groupby("Compound").size().describe().round(2))
print(df[["ModAvg", "HeadAvg", "ModStd", "HeadStd"]].describe().round(2))

for i, (tr, va) in enumerate(get_folds(df)):
    overlap = set(df.Compound.iloc[tr]) & set(df.Compound.iloc[va])
    print(f"fold {i}: train={len(tr)} valid={len(va)} shared compounds={len(overlap)}")

# Constant-prediction reference: predict the training mean everywhere
for col in ["ModAvg", "HeadAvg"]:
    pred = df[col].copy()
    for tr, va in get_folds(df):
        pred.iloc[va] = df[col].iloc[tr].mean()
    print(col, "mean-baseline RMSE:", round(evaluate(df.Compound, df[col], pred)["rmse"], 3))
