"""Summarize the raw load-test files written by locustfile.py.

    python deploy/loadtest/analyze.py steps   results/steps.csv   --step-seconds 60
    python deploy/loadtest/analyze.py failure results/failure.csv --window 10

"steps" prints one row per load step and draws latency, errors, throughput and the source of the
answers against the number of users. The first seconds of each step (ramp-up) are left out.
"failure" does the same against time, for the test in which the model is switched off.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["steps", "failure"])
parser.add_argument("file")
parser.add_argument("--step-seconds", type=int, default=60)
parser.add_argument("--skip", type=int, default=15, help="seconds left out at the start of a step")
parser.add_argument("--window", type=int, default=10)
parser.add_argument("--p95-limit", type=float, default=1000, help="service level: p95 latency in ms")
args = parser.parse_args()

df = pd.read_csv(args.file, keep_default_na=False)
prefix = os.path.splitext(args.file)[0]
COLORS = {"model": "#1C7293", "cache": "#7FB7BE", "fallback": "#E8A33D", "error": "#B5532F"}
df["kind"] = np.where(df["ok"] == 1, df["source"], "error")

if args.mode == "steps":
    df["step"] = (df["elapsed_s"] // args.step_seconds).astype(int)
    steady = df[df["elapsed_s"] % args.step_seconds >= args.skip]
    rows = []
    for step, part in steady.groupby("step"):
        seconds = args.step_seconds - args.skip
        rows.append({"users": int(part["users"].median()), "requests": len(part),
                     "requests_per_s": round(len(part) / seconds, 2),
                     "p50_ms": round(part["latency_ms"].quantile(0.5)),
                     "p95_ms": round(part["latency_ms"].quantile(0.95)),
                     "p99_ms": round(part["latency_ms"].quantile(0.99)),
                     "error_%": round(100 * (part["ok"] == 0).mean(), 2),
                     "model_%": round(100 * (part["kind"] == "model").mean(), 1),
                     "cache_%": round(100 * (part["kind"] == "cache").mean(), 1),
                     "fallback_%": round(100 * (part["kind"] == "fallback").mean(), 1),
                     "instances": part.loc[part["instance"] != "", "instance"].nunique(),
                     "model_server_ms": round(pd.to_numeric(part.loc[part["kind"] == "model", "server_ms"]).mean())
                     if (part["kind"] == "model").any() else None})
    table = pd.DataFrame(rows)
    table["within_service_level"] = (table["p95_ms"] <= args.p95_limit) & (table["error_%"] < 1)
    table.to_csv(prefix + "_summary.csv", index=False)
    print(table.to_string(index=False))
    good = table[table["within_service_level"]]
    full = good[good["fallback_%"] < 5]
    print(f"\nMax users with p95 <= {args.p95_limit:.0f} ms and < 1% errors: "
          f"{good['users'].max() if len(good) else 'none'}")
    print(f"... and with fewer than 5% fallback answers: {full['users'].max() if len(full) else 'none'}")

    x = np.arange(len(table))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(x, table["p50_ms"], marker="o", color="#7FB7BE", label="p50")
    axes[0].plot(x, table["p95_ms"], marker="o", color="#1C7293", label="p95")
    axes[0].axhline(args.p95_limit, color="#B5532F", linestyle="--", linewidth=1, label="p95 limit")
    axes[0].set_ylabel("latency (ms)"); axes[0].set_title("Latency"); axes[0].legend(frameon=False)
    axes[1].bar(x, table["requests_per_s"], color="#1C7293")
    axes[1].set_ylabel("requests per second"); axes[1].set_title("Throughput")
    for i, e in enumerate(table["error_%"]):
        axes[1].text(i, table["requests_per_s"][i], f"{e:.1f}% err", ha="center", va="bottom", fontsize=8)
    bottom = np.zeros(len(table))
    for kind in ["model", "cache", "fallback"]:
        axes[2].bar(x, table[kind + "_%"], bottom=bottom, color=COLORS[kind], label=kind)
        bottom += table[kind + "_%"].to_numpy()
    axes[2].bar(x, table["error_%"], bottom=bottom, color=COLORS["error"], label="error")
    axes[2].set_ylabel("share of answers (%)"); axes[2].set_title("Where the answer came from")
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(table["users"]); ax.set_xlabel("concurrent users")
        ax.spines[["top", "right"]].set_visible(False)
else:
    df["bucket"] = (df["elapsed_s"] // args.window).astype(int) * args.window
    grouped = df.groupby("bucket")
    table = pd.DataFrame({"requests": grouped.size(),
                          "p95_ms": grouped["latency_ms"].quantile(0.95).round(),
                          "error_%": grouped["ok"].apply(lambda s: round(100 * (s == 0).mean(), 2))})
    for kind in ["model", "cache", "fallback"]:
        table[kind + "_%"] = grouped["kind"].apply(lambda s, k=kind: round(100 * (s == k).mean(), 1))
    table.to_csv(prefix + "_summary.csv")
    print(table.to_string())
    print(f"\nRequests {len(df)}, errors {int((df['ok'] == 0).sum())} "
          f"({100 * (df['ok'] == 0).mean():.2f}%), fallback answers {int((df['kind'] == 'fallback').sum())}")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    bottom = np.zeros(len(table))
    for kind in ["model", "cache", "fallback"]:
        axes[0].bar(table.index, table[kind + "_%"], width=args.window * 0.9, bottom=bottom,
                    color=COLORS[kind], label=kind, align="edge")
        bottom += table[kind + "_%"].to_numpy()
    axes[0].bar(table.index, table["error_%"], width=args.window * 0.9, bottom=bottom,
                color=COLORS["error"], label="error", align="edge")
    axes[0].set_ylabel("share of answers (%)"); axes[0].legend(frameon=False, ncol=4, fontsize=8)
    axes[0].set_title("Failure test: the model is switched off, then on again")
    axes[1].plot(table.index + args.window / 2, table["p95_ms"], marker="o", color="#1C7293")
    axes[1].set_ylabel("p95 latency (ms)"); axes[1].set_xlabel("seconds since the start of the test")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(prefix + ".png", dpi=160)
print("wrote", prefix + ".png")
