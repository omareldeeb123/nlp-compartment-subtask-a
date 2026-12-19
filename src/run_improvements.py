"""Improvement and encoder-comparison experiments on top of the main system.

Usage: python src/run_improvements.py SEED [--backup DIR] [--only NAME ...]
Finished runs are skipped, so the script is safe to start again after an interruption.
"""
import argparse
import os
import shutil
import subprocess
import sys

# name: (flags, epochs). All variants start from `main` and change a single setting.
VARIANTS = {
    "tune_ep5": (["--epochs", "5"], 5),
    "tune_lr3e5": (["--lr", "3e-5"], 3),
    "aux_std": (["--aux-std"], 3),
    # Different pretrained encoder, same recipe as the final system (main, 5 epochs).
    "roberta_base": (["--model", "roberta-base", "--epochs", "5"], 5),
}

parser = argparse.ArgumentParser()
parser.add_argument("seed")
parser.add_argument("--backup", default=None)
parser.add_argument("--only", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
args = parser.parse_args()

for name in args.only:
    flags, epochs = VARIANTS[name]
    result = f"results/{name}_seed{args.seed}_folds5_ep{epochs}.json"
    saved = os.path.join(args.backup, os.path.basename(result)) if args.backup else None
    if os.path.exists(result) or (saved and os.path.exists(saved)):
        print("skip", name, "(already done)", flush=True)
        continue
    print("=====", name, "=====", flush=True)
    subprocess.run([sys.executable, "src/train_main.py", "--name", name, "--seed", args.seed, *flags],
                   check=True)
    if args.backup:
        shutil.copytree("results", args.backup, dirs_exist_ok=True)
