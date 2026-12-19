# SemEval-2027 Task 5 (ComPartMENT), Subtask A: English noun compounds

This repository contains our system for **Subtask A (noun compounds), English only** of
[SemEval-2027 Task 5](https://sites.google.com/view/semeval-compartment). We did not
participate in the German part of the subtask.

## 1. Task and metrics

Given a noun compound (for example `flea market`) and a sentence that contains it, the system
predicts two scores between 0 and 5: how much the **modifier** (`flea`) and the **head**
(`market`) keep their literal meaning in that sentence. The gold labels are the mean of human
ratings (`ModAvg`, `HeadAvg`).

The organizers use three metrics per target (modifier and head are evaluated separately):

| Metric | Definition |
|---|---|
| Compositionality correlation (main) | Spearman's rho between predicted and gold scores over all sentences |
| Context variance correlation | Standard deviation of the predictions per compound, correlated (Spearman) with the standard deviation of the gold scores per compound |
| RMSE | Root mean squared error between predicted and gold scores |

`src/metrics.py` implements all three and gives the same numbers as the official `evaluation.py`
from the organizers' Starting Kit (checked on our held-out predictions). Standard deviations use
`ddof=1` (the pandas default); compounds with a single sentence have no standard deviation and
are skipped for the variance metric.

## 2. Repository structure

```
.
├── README.md
├── requirements.txt       libraries (no fixed versions)
├── requirements-lock.txt  exact versions of the last full check
├── data/                  en-nn-train.tsv, the training file (source and terms in data/README.md)
├── deploy/                the model as a cloud service: API, fallback, load test, design document
├── scripts/run_all.sh     reproduces every reported number
├── src/
│   ├── data.py            data loading and deterministic compound-level 5-fold split
│   ├── metrics.py         the three official metrics
│   ├── text_utils.py      finds the compound in the sentence and marks it
│   ├── explore.py         dataset statistics and fold sanity check
│   ├── baseline_tfidf.py  baseline 1: TF-IDF + Ridge regression
│   ├── baseline_similarity.py  baseline 2: BERT embedding similarity + linear regression
│   ├── train_main.py      main system (DeBERTa-v3-base) and all ablation switches
│   ├── run_ablations.py   runs all system variants for one seed
│   ├── run_improvements.py  runs the improvement experiments for one seed
│   ├── summarize.py       mean / std table over seeds
│   ├── error_analysis.py  seed ensemble check and error analysis
│   ├── train_final.py     final system: train on all data, predict the test file, write the submission
│   └── predict.py         predict scores for new sentences with the saved weights
└── results/               JSON scores and per-sentence predictions of every run
```

## 3. Environment

Tested on Google Colab (Python 3.13, NVIDIA T4 GPU, 16 GB). Any CUDA GPU with at least
16 GB should work; the baselines and `explore.py` run on CPU.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Notes:
- `requirements.txt` lists the libraries without fixed versions, so it installs on any recent
  Python. `requirements-lock.txt` holds the exact versions with which the code was last checked
  from a clean environment (Python 3.12: both baselines, a short training run, `train_final.py`
  and `predict.py`). If a newer release breaks something, run
  `pip install -r requirements-lock.txt` instead.
- `protobuf>=7.36.1` is needed to load the DeBERTa-v3 tokenizer with recent `transformers`.
  Older protobuf versions make the tokenizer fail with a "Protobuf Gencode/Runtime" error.
- Models are downloaded from the Hugging Face Hub on first use
  (`microsoft/deberta-v3-base`, `bert-base-uncased`, `roberta-base`), so internet access is required.

## 4. Data

The training file `data/en-nn-train.tsv` is included in this repository, so no download is
needed. It has 3,480 sentences and 444 compounds. It was released by the task organizers on
[Codabench](https://www.codabench.org/competitions/17971/); its source and licence terms are in
[`data/README.md`](data/README.md).

Data note: inside each compound, the order of `ContextID` follows the head score very closely
(median Spearman 0.99 on the training file). **We never use `ContextID` or row order as a
feature.** Only `Compound`, `Mod`, `Head` and `Context` are given to the models.

## 5. Reproducing the results

All commands are run from the repository root (the scripts use the relative paths `data/`,
`results/` and `src/`).

| Goal | Command | Hardware | Time |
|---|---|---|---|
| Check the reported tables from the saved runs | section 5.0 | CPU | about 5 minutes |
| Check that training works | `python src/train_main.py --max-folds 1 --epochs 1 --name smoke` | GPU | a few minutes |
| Recompute every number from scratch | `bash scripts/run_all.sh` | GPU (T4) | 11 to 13 hours |

### 5.0 Quick check without a GPU

The `results/` folder holds the scores and the held-out predictions of every run, so the tables in
section 6 can be rebuilt without training anything:

```bash
python src/explore.py data/en-nn-train.tsv          # 3,480 rows, 444 compounds, 0 shared compounds per fold
python src/baseline_tfidf.py data/en-nn-train.tsv   # Spearman 0.234 (modifier) / 0.338 (head)
python src/baseline_similarity.py data/en-nn-train.tsv   # Spearman 0.190 / 0.222, about 3 minutes on CPU
python src/summarize.py results                     # mean and std over seeds = table in section 6
python src/error_analysis.py data/en-nn-train.tsv \
    results/tune_ep5_seed42_folds5_ep5_predictions.tsv \
    results/tune_ep5_seed43_folds5_ep5_predictions.tsv \
    results/tune_ep5_seed44_folds5_ep5_predictions.tsv   # ensemble: Spearman 0.622 / 0.637
```

Both baselines are deterministic and gave exactly the numbers of section 6 when rerun on a
CPU-only machine.

### 5.1 One command

```bash
bash scripts/run_all.sh
```

This runs the data check, both baselines, all six system variants, the improvement
experiments and the RoBERTa comparison for seeds 42, 43 and 44, and prints the final table. Expected time on a T4: about
15 to 35 minutes per variant and seed (roughly 11 to 13 hours in total). The script can be stopped and restarted: finished
runs are skipped.

### 5.2 Step by step

```bash
# 1. Dataset statistics and check that the folds never share a compound
python src/explore.py data/en-nn-train.tsv

# 2. Baselines (CPU is enough for the first, a GPU is faster for the second)
python src/baseline_tfidf.py data/en-nn-train.tsv
python src/baseline_similarity.py data/en-nn-train.tsv

# 3. Quick smoke test of the main system (1 fold, 1 epoch, a few minutes)
python src/train_main.py --max-folds 1 --epochs 1 --name smoke

# 4. All system variants for one seed (add 43 and 44 for the full study)
python src/run_ablations.py 42

# 5. Mean and standard deviation over seeds
python src/summarize.py results

# 6. Seed ensemble and error analysis of the final system (uses the saved held-out predictions)
python src/error_analysis.py data/en-nn-train.tsv \
    results/tune_ep5_seed42_folds5_ep5_predictions.tsv \
    results/tune_ep5_seed43_folds5_ep5_predictions.tsv \
    results/tune_ep5_seed44_folds5_ep5_predictions.tsv
```

Every run writes `results/<variant>_seed<seed>_folds5_ep<epochs>.json` (scores) and a matching
`_predictions.tsv` (one prediction per training sentence, from the fold where it was held out).
The baselines write `results/baseline_tfidf.json` and `results/baseline_similarity.json`.

### 5.3 Running on Google Colab

Upload the repository folder, select a GPU runtime (`Runtime > Change runtime type > T4 GPU`) and run:

```python
!pip install -q -r requirements.txt
!python src/run_ablations.py 42 /content/drive/MyDrive/nlp_results   # 2nd argument: optional backup folder
```

### 5.4 System variants

All variants use DeBERTa-v3-base, 3 epochs, batch size 16, learning rate 2e-5 (encoder) and
1e-4 (output layers), max length 256 tokens. Hyperparameters were not tuned.

| Variant | Flags | What changes |
|---|---|---|
| `no_context` | `--no-context` | The model sees only the compound, not the sentence |
| `main` | (none) | The compound is wrapped in `[TGT]...[/TGT]` markers inside the sentence; two outputs (modifier, head) |
| `grouped` | `--grouped` | As `main`, but batches contain sentences of the same compound |
| `rank` | `--grouped --rank-weight 1.0` | Adds a pairwise ranking loss between sentences of the same compound |
| `split` | `--grouped --split` | Score = usual score of the compound + change caused by the sentence |
| `full` | `--grouped --split --rank-weight 1.0` | Both additions together |

### 5.5 Improvement experiments

Each experiment changes exactly one setting of `main`. All were run on seed 42; the ones that
looked best (`tune_ep5`, `aux_std`) were then confirmed on seeds 43 and 44. `roberta_base` was run
on all three seeds to check the choice of encoder:

| Variant | Change |
|---|---|
| `tune_ep5` | 5 epochs instead of 3 |
| `tune_lr3e5` | encoder learning rate 3e-5 instead of 2e-5 |
| `aux_std` | extra outputs that predict the rater standard deviations (`ModStd`, `HeadStd`), loss weight 0.5 |
| `roberta_base` | `roberta-base` instead of DeBERTa-v3-base, 5 epochs, all other settings unchanged (no separate tuning) |

```bash
python src/run_improvements.py 42
python src/run_improvements.py 43 --only tune_ep5 aux_std roberta_base
python src/run_improvements.py 44 --only tune_ep5 aux_std roberta_base
```

### 5.6 Final system and submission file

The final system is `main` trained for 5 epochs (`tune_ep5`) on the whole training file, with the
predictions of 3 seeds averaged. After the test file is released:

```bash
python src/train_final.py --test data/en-nn-test.tsv
```

This writes `submission/en-nn-pred.tsv` (no header; columns `ContextID`, modifier score, head
score, tab separated), `submission/submission.zip` for Codabench, one prediction file per seed,
and the trained weights in `models/` (about 0.7 GB per seed, not committed to git). About 5 to 10
minutes per seed on a T4.

To only train and save the model (no test file), for example for a demo or an API:

```bash
python src/train_final.py --seeds 42                     # weights in models/seed42/model.pt
python src/predict.py --compound "flea market" --sentence "We bought a lamp at the flea market."
python src/predict.py --file input.tsv --out predictions.tsv   # input needs columns Compound, Context
```

`src/predict.py` also provides a `Predictor` class (load the weights once, then call
`predict([(compound, sentence), ...])`) that can be used inside a web service. The scores are in
0..5 (0 = non-literal use, 5 = fully literal).

### 5.7 Cloud service (bonus)

The trained model runs as a public web service: https://literallens.vercel.app

```bash
curl -X POST https://literallens.vercel.app/api/predict -H 'content-type: application/json' \
  -d '{"compound": "night owl", "sentence": "My brother is a night owl and never sleeps before three."}'
```

The service caches answers and falls back to a table of mean ratings when the model is off, slow
or overloaded. In the load test it answered 500 concurrent users (184 requests per second) with no
failed request. The code, the deployment steps and the load test are in
[`deploy/README.md`](deploy/README.md); the system design, the failure test, the cost estimate and
the business plan are in
[`deploy/design/LiteralLens_design_document.pdf`](deploy/design/LiteralLens_design_document.pdf).

## 6. Results

**Development results**: 5-fold cross-validation on the official training file, folds split by
compound so that no compound appears in both training and validation. Mean ± standard deviation
over seeds 42, 43 and 44. These are not test results.

| System | Spearman Mod | Spearman Head | Variance Mod | Variance Head | RMSE Mod | RMSE Head |
|---|---|---|---|---|---|---|
| TF-IDF + Ridge | 0.234 | 0.338 | 0.090 | -0.032 | 1.019 | 0.869 |
| BERT similarity | 0.190 | 0.222 | 0.043 | 0.084 | 0.974 | 0.873 |
| `no_context` | 0.548 ± 0.019 | 0.533 ± 0.014 | n/a | n/a | 0.916 ± 0.009 | 0.773 ± 0.029 |
| `main` | 0.582 ± 0.012 | 0.608 ± 0.009 | 0.294 ± 0.038 | 0.371 ± 0.014 | 0.817 ± 0.015 | 0.706 ± 0.012 |
| `grouped` | 0.590 ± 0.007 | 0.608 ± 0.015 | 0.283 ± 0.009 | 0.352 ± 0.032 | 0.808 ± 0.018 | 0.703 ± 0.019 |
| `tune_ep5` (final) | **0.599 ± 0.006** | **0.617 ± 0.006** | 0.302 ± 0.014 | 0.372 ± 0.024 | 0.800 ± 0.023 | 0.698 ± 0.013 |
| `aux_std` | 0.589 ± 0.008 | 0.611 ± 0.004 | 0.309 ± 0.003 | 0.366 ± 0.030 | 0.820 ± 0.021 | 0.708 ± 0.013 |
| `roberta_base` (5 epochs) | 0.514 ± 0.010 | 0.539 ± 0.008 | 0.240 ± 0.029 | 0.282 ± 0.015 | 0.883 ± 0.008 | 0.756 ± 0.010 |
| `rank` | 0.571 ± 0.012 | 0.588 ± 0.012 | 0.280 ± 0.023 | 0.337 ± 0.062 | 0.816 ± 0.012 | 0.721 ± 0.010 |
| `split` | 0.580 ± 0.006 | 0.581 ± 0.013 | 0.086 ± 0.024 | 0.168 ± 0.057 | 0.868 ± 0.027 | 0.733 ± 0.013 |
| `full` | 0.573 ± 0.006 | 0.580 ± 0.013 | 0.119 ± 0.022 | 0.154 ± 0.030 | 0.869 ± 0.037 | 0.736 ± 0.021 |

The baselines are deterministic, so they have one value. `no_context` gives the same score to
every sentence of a compound, so the variance metric is undefined.

**Organizers' official baseline:** the task Starting Kit contains the official scorer but no
baseline system, and the task page lists no baseline scores (checked on 19 December 2026). The two
baselines above are therefore our own, scored with the official metric. If the organizers show a
baseline on the leaderboard, it will be reported here next to our leaderboard result.

**Leaderboard (test) result:** `<TO BE FILLED AFTER THE EVALUATION PHASE, 10 to 31 January 2027>`

Findings: the sentence helps (`main` vs `no_context`); the score split clearly hurts the
context variance correlation; the ranking loss gives no gain; `main` and `grouped` differ by
less than one standard deviation over 3 seeds (no significance test was run).

Improvement experiments (3 seeds): training for 5 epochs improved the Spearman correlation of
`main` on every seed and for both targets (paired differences +0.011 to +0.024 for the modifier
and +0.006 to +0.014 for the head), so it is used in the final system. The gain is small, of the
same size as the seed standard deviation, and the variance correlation does not change.
`aux_std` is not better than `main` (differences between -0.003 and +0.014, mostly within noise).
A higher learning rate (`tune_lr3e5`) was only run on seed 42 (Spearman 0.593 / 0.607, variance
correlation 0.297 / 0.363, RMSE 0.830 / 0.699) and was not pursued.
Encoder comparison: `roberta-base` with the same recipe as the final system reaches Spearman
0.514 / 0.539, about 0.08 below DeBERTa-v3-base (`tune_ep5`) for both targets, which is far more
than the seed standard deviation (about 0.01). RoBERTa with the sentence is roughly as good as
DeBERTa without it (`no_context`). RoBERTa was not tuned separately, so this shows that DeBERTa is
better under the same recipe, not in general.
The choice of 5 epochs was made on seed 42 and then confirmed on seeds 43 and 44.
Averaging the 3 seeds of the final system `tune_ep5` (an ensemble of 3 models, held-out
predictions) gives Spearman 0.622 / 0.637 (modifier / head), variance correlation 0.317 / 0.365
and RMSE 0.777 / 0.679, better than any single seed (Spearman 0.595 to 0.606 / 0.612 to 0.623).

Error analysis of the final ensemble (`src/error_analysis.py`, held-out predictions):
- Most of the Spearman correlation comes from telling compounds apart (between-compound
  rho 0.767 / 0.807). Within a compound, the correlation with the sentence-level gold scores is
  low (0.185 / 0.163), so the model captures context-dependent changes only weakly.
- The predictions are pulled toward the mean: sentences with a gold score between 0 and 1 are
  overestimated by about 2.0 on average (modifier and head), those between 4 and 5 are slightly
  underestimated (about -0.2 to -0.3).
- The modifier is harder than the head (RMSE 0.777 vs 0.679).
- Larger errors go with larger disagreement between raters (Spearman of absolute error vs rater
  standard deviation: 0.27 modifier, 0.33 head).
- The worst compounds are mostly idiomatic or opaque ones, for example `hen party`,
  `flea market`, `bull market`, `box office` (modifier) and `corn dog`, `fashion plate`,
  `family tree` (head): the model predicts a literal reading where annotators saw a non-literal one.

## 7. Reproducibility notes

- **Seeds:** `set_seed(seed)` is called before every fold; seeds 42, 43 and 44 are used.
- **Folds:** `src/data.py` builds the folds with a deterministic greedy assignment of compounds
  (largest first), so they are identical on every machine and library version.
- **GPU nondeterminism:** deep learning kernels are not bit-for-bit deterministic. Rerunning on
  other hardware can change scores in the third decimal place, within the reported standard deviation.
- **No test labels** are used anywhere. Model selection and all ablations use the training file only.
- The `results/` folder in this repository holds the files behind the numbers above.

## 8. Declaration of AI tool use

We used an AI assistant (Claude, by Anthropic) for planning, writing and debugging parts of the
code, and for drafting this README. The team ran all experiments, checked the outputs, and
can explain every part of the code and the results.

## 9. Individual contributions

| Member | Code and experiments owned |
|---|---|
| Omar Eldeeb | Baselines (TF-IDF + Ridge, BERT-similarity regression), the `no_context` experiment, the `grouped` batching variant, and the RoBERTa-base encoder comparison (`roberta_base`) |
| Habiba Ali Ibrahim | Main model (`train_main.py`: DeBERTa-v3-base with `[TGT]` markers, span pooling, two-output head), the `main` runs, the 5-epoch and learning-rate experiments (`tune_ep5`, `tune_lr3e5`), and the final system (`train_final.py`, 3-seed ensemble, submission file) |
| Yussef Walaa | The `rank`, `split` and `full` variants (pairwise ranking loss, score-split architecture) and the `aux_std` experiment (auxiliary rater-standard-deviation outputs) |

Shared infrastructure (data loading and folds, metric code, experiment runner scripts, error
analysis, this README) was written by the whole team and is not counted as individual ownership.

## 10. References

- Task page: SemEval-2027 Task 5, ComPartMENT. https://sites.google.com/view/semeval-compartment
- He, Gao, Chen. 2023. DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with
  Gradient-Disentangled Embedding Sharing. ICLR 2023.
- Liu et al. 2019. RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.
- Devlin, Chang, Lee, Toutanova. 2019. BERT: Pre-training of Deep Bidirectional Transformers for
  Language Understanding. NAACL 2019.
- Libraries: PyTorch, Hugging Face Transformers, scikit-learn, SciPy, pandas.
