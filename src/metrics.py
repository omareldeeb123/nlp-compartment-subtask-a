import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def evaluate(compounds, gold, pred):
    df = pd.DataFrame({"c": np.asarray(compounds), "g": np.asarray(gold), "p": np.asarray(pred)})
    std = df.groupby("c")[["g", "p"]].std().dropna()
    return {
        "spearman": spearmanr(df["g"], df["p"]).correlation,
        "variance_corr": spearmanr(std["g"], std["p"]).correlation,
        "rmse": float(np.sqrt(((df["g"] - df["p"]) ** 2).mean())),
    }
