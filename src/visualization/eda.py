"""
Exploratory Data Analysis for the credit card fraud dataset.

Run with:  python -m src.visualization.eda

Produces reports/figures/eda_*.png and prints key summary stats to stdout.
This is deliberately a plain script (not a notebook) so it can run
headlessly and be part of CI, but every figure it produces is exactly what
you'd put in the first few cells of an EDA notebook.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.config import get_logger, load_config


def run(config_path: str = "config/config.yaml"):
    config = load_config(config_path)
    logger = get_logger("eda")

    raw_path = Path(config["paths"]["raw_data"])
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data not found at {raw_path}. See README.md to obtain it.")

    df = pd.read_csv(raw_path)
    figures_dir = Path(config["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Class balance:\n{df['Class'].value_counts()}")
    logger.info(f"Fraud rate: {df['Class'].mean():.4%}")
    logger.info(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    logger.info(f"Amount summary:\n{df['Amount'].describe()}")

    # 1. Class imbalance bar chart
    fig, ax = plt.subplots(figsize=(5, 4))
    df["Class"].value_counts().plot(kind="bar", ax=ax, color=["#2980b9", "#c0392b"])
    ax.set_xticklabels(["Legitimate", "Fraud"], rotation=0)
    ax.set_title(f"Class Distribution (fraud rate: {df['Class'].mean():.3%})")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_class_balance.png", dpi=150)
    plt.close(fig)

    # 2. Amount distribution by class (log scale)
    fig, ax = plt.subplots(figsize=(7, 4))
    for cls, color, label in [(0, "#2980b9", "Legitimate"), (1, "#c0392b", "Fraud")]:
        subset = df[df["Class"] == cls]["Amount"]
        ax.hist(np.log1p(subset), bins=50, alpha=0.5, color=color, label=label, density=True)
    ax.set_xlabel("log(1 + Amount)")
    ax.set_ylabel("Density")
    ax.set_title("Transaction Amount Distribution by Class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_amount_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Transactions over time by class
    fig, ax = plt.subplots(figsize=(9, 4))
    hour = (df["Time"] % 86400) / 3600
    for cls, color, label in [(0, "#2980b9", "Legitimate"), (1, "#c0392b", "Fraud")]:
        subset_hour = hour[df["Class"] == cls]
        ax.hist(subset_hour, bins=48, alpha=0.5, color=color, label=label, density=True)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Density")
    ax.set_title("Transaction Timing by Class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_time_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Correlation of V1-V28 with Class (top absolute correlations)
    v_cols = [c for c in df.columns if c.startswith("V")]
    corr_with_class = df[v_cols + ["Class"]].corr()["Class"].drop("Class").sort_values(key=abs, ascending=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    corr_with_class.plot(kind="barh", ax=ax, color="#8e44ad")
    ax.set_title("Correlation of PCA Components with Fraud Label")
    ax.set_xlabel("Pearson correlation")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_feature_correlation.png", dpi=150)
    plt.close(fig)

    logger.info(f"Saved EDA figures to {figures_dir}")
    logger.info(f"Top correlated features with Class:\n{corr_with_class.head(10)}")


if __name__ == "__main__":
    run()
