"""
Generate a synthetic dataset that mimics the schema and statistical
properties of the real Kaggle "Credit Card Fraud Detection" dataset
(https://www.kaggle.com/mlg-ulb/creditcardfraud).

WHY THIS EXISTS
----------------
The real dataset can't be auto-downloaded from inside this environment
(Kaggle requires authentication, and this sandbox has no network access).
This script produces a drop-in replacement with the same columns
(Time, V1..V28, Amount, Class) and a realistic ~0.17% fraud rate, so that
every stage of the pipeline (preprocessing, feature engineering, splitting,
training, evaluation) can be built, run, and unit-tested end-to-end.

>>> REPLACE WITH THE REAL DATA BEFORE DRAWING ANY CONCLUSIONS <<<
Download creditcard.csv from Kaggle and drop it in data/raw/creditcard.csv
(see README.md, section "Getting the real data"). The rest of the pipeline
does not need to change at all -- it only depends on the schema, not on
this synthetic generator.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_creditcard_data(
    n_samples: int = 50_000,
    fraud_rate: float = 0.0017,
    n_pca_features: int = 28,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic dataset shaped like the real credit card dataset.

    The real dataset's V1-V28 columns are PCA components of anonymized
    features. We approximate that structure by drawing legitimate
    transactions from a standard multivariate normal, and fraudulent
    transactions from a shifted / more dispersed distribution so that a
    model has learnable signal to find, exactly like in the real data.
    """
    rng = np.random.default_rng(random_state)

    n_fraud = max(int(n_samples * fraud_rate), 1)
    n_legit = n_samples - n_fraud

    # --- PCA-like features (V1...V28) ---
    legit_V = rng.normal(loc=0.0, scale=1.0, size=(n_legit, n_pca_features))
    # Fraudulent transactions: shifted mean + higher variance on a subset of
    # components, mimicking the fact that a handful of PCA components carry
    # most of the discriminative signal in the real dataset.
    fraud_shift = np.zeros(n_pca_features)
    informative_idx = rng.choice(n_pca_features, size=8, replace=False)
    fraud_shift[informative_idx] = rng.uniform(2.0, 4.5, size=8) * rng.choice([-1, 1], size=8)
    fraud_V = rng.normal(loc=fraud_shift, scale=1.6, size=(n_fraud, n_pca_features))

    V = np.vstack([legit_V, fraud_V])

    # --- Time: seconds elapsed since first transaction (2 days worth) ---
    time_seconds = np.sort(rng.uniform(0, 172_800, size=n_samples))

    # --- Amount: log-normal, fraud tends to cluster at lower/mid amounts
    #     in the real dataset, with some high-value outliers ---
    legit_amount = rng.lognormal(mean=3.0, sigma=1.2, size=n_legit)
    fraud_amount = rng.lognormal(mean=2.2, sigma=1.5, size=n_fraud)
    amount = np.concatenate([legit_amount, fraud_amount])
    amount = np.round(np.clip(amount, 0, 25_000), 2)

    labels = np.concatenate([np.zeros(n_legit), np.ones(n_fraud)])

    df = pd.DataFrame(V, columns=[f"V{i}" for i in range(1, n_pca_features + 1)])
    df["Amount"] = amount
    df["Class"] = labels.astype(int)

    # Shuffle rows (fraud rows were appended at the end), then re-attach a
    # sorted Time column so the data looks time-ordered like the original.
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    df.insert(0, "Time", time_seconds)

    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, default="data/raw/creditcard.csv")
    parser.add_argument("--n-samples", type=int, default=50_000)
    parser.add_argument("--fraud-rate", type=float, default=0.0017)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    df = generate_synthetic_creditcard_data(
        n_samples=args.n_samples,
        fraud_rate=args.fraud_rate,
        random_state=args.random_state,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Synthetic dataset written to: {output_path}")
    print(f"Shape: {df.shape}")
    print(f"Fraud rate: {df['Class'].mean():.4%}")


if __name__ == "__main__":
    main()
