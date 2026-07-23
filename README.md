# Credit Card Fraud Detection — End-to-End ML Pipeline

A production-style, end-to-end machine learning project built around the
[Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data).
The goal of this project is not just to train a model, but to demonstrate
every stage of a real ML pipeline the way it's built in industry: modular
code, config-driven experiments, correct handling of class imbalance,
leakage-free preprocessing, hyperparameter search, business-aware
evaluation, and a UI to try the model interactively.

## About the dataset

- 284,807 transactions made by European cardholders in September 2013.
- 492 are fraudulent → **0.172% positive class rate** (extreme imbalance).
- Features `V1`...`V28` are the result of a PCA transformation applied by
  the original authors for confidentiality — they cannot be un-transformed
  or mapped back to real-world meaning. Only `Time` (seconds since the
  first transaction) and `Amount` are in their original form.

## Getting the real data

This sandbox has no internet access, so the real CSV isn't bundled in this
zip. Two options:

**Option A — use the real data (recommended for actual conclusions):**
1. Download `creditcard.csv` from Kaggle (link above) — requires a free
   Kaggle account.
2. Place it at `data/raw/creditcard.csv`.
3. Run the pipeline (see below).

**Option B — try the pipeline immediately with synthetic data:**
```bash
python -m src.data.generate_synthetic --output data/raw/creditcard.csv
```
This creates a schema-identical CSV (`Time, V1...V28, Amount, Class`) with a
realistic ~0.17% fraud rate and learnable signal, so every stage of the
pipeline can be exercised end-to-end. It exists purely so the code is
runnable out of the box — **swap in the real file before drawing any
actual conclusions about fraud patterns.** No other code changes needed;
everything downstream only depends on the schema.

## Project structure

```
├── app.py                       # Streamlit UI (single-txn scoring, batch scoring, model report)
├── main.py                      # Runs the full pipeline end-to-end
├── config/config.yaml           # ALL tunable parameters live here
├── data/
│   ├── raw/                     # Original, untouched CSV
│   ├── interim/                 # Cleaned/validated data (parquet)
│   └── processed/               # train.parquet / val.parquet / test.parquet
├── src/
│   ├── data/
│   │   ├── generate_synthetic.py  # Synthetic data generator (see above)
│   │   ├── make_dataset.py        # Stage 1: load, validate, clean
│   │   └── split_data.py          # Stage 3: train/val/test split
│   ├── features/
│   │   ├── build_features.py      # Stage 2: feature engineering (sklearn Transformer)
│   │   └── imbalance.py           # Class weighting / undersampling / SMOTE
│   ├── models/
│   │   ├── train.py               # Stage 4: model registry, hyperparameter search, selection
│   │   ├── evaluate.py            # Stage 5: test-set metrics, threshold optimization, plots
│   │   └── predict.py             # Inference wrapper for scoring new transactions
│   ├── visualization/eda.py       # Standalone EDA script -> reports/figures/eda_*.png
│   └── utils/config.py            # Config loader + shared logger factory
├── tests/                        # pytest unit tests for the pipeline logic
├── models/                        # Saved pipeline (best_model.joblib) + training results
├── reports/                       # evaluation_report.json + figures/
└── requirements.txt
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

`xgboost` and `imbalanced-learn` are optional dependencies — the pipeline
detects if they're missing and automatically falls back (skips XGBoost as a
candidate model; falls back from SMOTE/undersampling to class-weighting)
rather than crashing.

## Running the pipeline

Run everything in one shot:
```bash
python main.py
```

Or run each stage independently (useful while developing/debugging):
```bash
python -m src.data.make_dataset      # load, validate, clean -> data/interim/
python -m src.data.split_data        # split -> data/processed/
python -m src.models.train           # train + hyperparameter search -> models/best_model.joblib
python -m src.models.evaluate        # test-set evaluation -> reports/
python -m src.visualization.eda      # exploratory plots -> reports/figures/
```

Score new transactions from the command line:
```bash
python -m src.models.predict --input new_transactions.csv --output scored.csv
```

## Try it interactively (Streamlit UI)

```bash
streamlit run app.py
```

Three tabs:
- **Single Transaction** — manually enter `Time`, `Amount`, and `V1..V28`
  (or load a random real row / a random known-fraud row) and see the
  predicted fraud probability against the recommended decision threshold.
- **Batch Scoring** — upload a CSV of transactions (or use a random sample
  from the raw data) and download the scored results, with live PR-AUC/F1
  if true labels are present.
- **Model Report** — the same metrics, curves, and confusion matrix
  produced by `evaluate.py`, plus the validation-set model comparison
  table, without digging through the `reports/` folder.

## Key design decisions (and why)

**Primary metric is PR-AUC, not accuracy.** With ~0.17% fraud, a model that
predicts "legitimate" for everything scores 99.8% accuracy while catching
zero fraud. ROC-AUC is also misleadingly optimistic here because the huge
number of true negatives dominates the false-positive-rate axis.
Average precision (PR-AUC) is used as the primary metric throughout
training, model selection, and hyperparameter search.

**Feature engineering as a proper `sklearn` Transformer.**
`FraudFeatureEngineer` (in `src/features/build_features.py`) implements
`fit`/`transform`, so it plugs directly into a `Pipeline` alongside the
model. This guarantees the exact transformation fit on training data
(scaler statistics, log-amount z-score baseline, etc.) is what's applied at
validation, test, and inference time — no train/serve skew.

**Imbalance handling only touches the training fold.** Class weighting is
safe to use anywhere since it only reshapes the loss function, but
undersampling/SMOTE change the data itself and are wrapped inside an
`imbalanced-learn` `Pipeline` so that hyperparameter search resamples fresh
on every CV fold, never leaking resampled synthetic points across folds
or into validation/test.

**Threshold optimization instead of the default 0.5 cutoff.**
`evaluate.py` sweeps thresholds and reports both the F1-optimal and the
cost-optimal threshold (using configurable `false_negative_cost` /
`false_positive_cost` from `config.yaml`), since in fraud detection missing
a fraud (false negative) and blocking a legitimate purchase (false
positive) have very different real dollar costs — picking a threshold is a
business decision, not just a statistical one.

**Two split strategies.** `config.yaml`'s `split.strategy` supports
`stratified` (classic random split, matches literature benchmarks on this
dataset) and `time_based` (train on earlier transactions, test on later
ones — closer to how the model is actually used in production and avoids
any temporal leakage).

**Everything is config-driven.** Model choice, hyperparameter grids, split
strategy, imbalance strategy, and business costs all live in
`config/config.yaml` — no retraining code needs to change to try a
different configuration.

## Testing

```bash
pytest tests/ -v --cov=src
```

Covers data validation/cleaning, feature engineering correctness
(determinism, no leakage of nulls, correct derived features), and the
imbalance-handling utilities.

## Suggested next steps

- Swap in the real Kaggle CSV and re-run `python main.py`.
- Try `split.strategy: time_based` in `config.yaml` and compare test PR-AUC
  against the stratified split — a meaningful drop signals the fraud
  pattern is non-stationary over time.
- Try `imbalance.strategy: smote` vs `undersample` vs `class_weight` and
  compare validation PR-AUC per model in `models/training_results.json`.
- Add MLflow tracking (`mlflow.enabled: true` in config.yaml is a hook, not
  fully wired) if you want experiment history across many runs.
- Package `FraudPredictor` (in `src/models/predict.py`) behind a small
  FastAPI service for a real-time scoring endpoint.
