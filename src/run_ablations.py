"""Run every ablation variant for one seed (5-fold cross-validation each).

Usage: python src/run_ablations.py SEED [BACKUP_DIR]
Finished runs are skipped, so the script is safe to start again after an interruption.
BACKUP_DIR (optional, e.g. a Google Drive folder) receives a copy of results/ after each run.
"""
import os
import shutil
import subprocess
import sys

VARIANTS = {
    "main": [],
    "no_context": ["--no-context"],
    "grouped": ["--grouped"],
    "split": ["--grouped", "--split"],
    "rank": ["--grouped", "--rank-weight", "1.0"],
    "full": ["--grouped", "--split", "--rank-weight", "1.0"],
}

seed = sys.argv[1] if len(sys.argv) > 1 else "42"
backup = sys.argv[2] if len(sys.argv) > 2 else None

for name, flags in VARIANTS.items():
    done = f"results/{name}_seed{seed}_folds5_ep3.json"
    saved = os.path.join(backup, os.path.basename(done)) if backup else None
    if os.path.exists(done) or (saved and os.path.exists(saved)):
        print("skip", name, "(already done)", flush=True)
        continue
    print("=====", name, "=====", flush=True)
    subprocess.run([sys.executable, "src/train_main.py", "--name", name, "--seed", seed, *flags],
                   check=True)
    if backup:
        shutil.copytree("results", backup, dirs_exist_ok=True)
