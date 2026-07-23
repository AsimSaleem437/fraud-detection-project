"""
Stage 1 of the pipeline: load the raw CSV, validate it, clean it, and persist
a clean "interim" dataset. Keeping this as its own stage means every later
stage can assume the data is already schema-validated and deduplicated.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils.config import load_config, get_logger

REQUIRED_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount", "Class"]


class DataValidationError(Exception):
    """Raised when the raw data does not match the expected schema/quality bar."""


def validate_raw_data(df: pd.DataFrame, expected_fraud_rate_max: float, logger) -> None:
    """Run a series of sanity checks before letting data enter the pipeline.

    Industry practice: never let a training pipeline silently run on data
    that doesn't match assumptions. Fail loudly and early instead.
    """
    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {missing_cols}")

    if df.empty:
        raise DataValidationError("Loaded dataframe is empty.")

    n_nulls = df[REQUIRED_COLUMNS].isnull().sum().sum()
    if n_nulls > 0:
        logger.warning(f"Found {n_nulls} null values across required columns.")

    if not set(df["Class"].unique()).issubset({0, 1}):
        raise DataValidationError(f"Unexpected values in Class column: {df['Class'].unique()}")

    fraud_rate = df["Class"].mean()
    logger.info(f"Fraud rate in raw data: {fraud_rate:.4%}")
    if fraud_rate > expected_fraud_rate_max:
        logger.warning(
            f"Fraud rate {fraud_rate:.4%} exceeds the expected max of "
            f"{expected_fraud_rate_max:.4%}. Double-check the data source."
        )

    n_negative_amount = (df["Amount"] < 0).sum()
    if n_negative_amount > 0:
        logger.warning(f"Found {n_negative_amount} rows with negative Amount.")


def clean_data(df: pd.DataFrame, drop_duplicates: bool, logger) -> pd.DataFrame:
    """Deduplicate and do minimal, defensible cleaning.

    We deliberately do NOT impute or drop nulls here for V1-V28 -- in the
    real dataset there are none, and any nulls found should be investigated
    rather than silently patched. Amount nulls (if any) are handled in the
    feature engineering stage, not here, to keep this stage a pure "clean +
    validate" step.
    """
    n_before = len(df)

    if drop_duplicates:
        df = df.drop_duplicates()
        n_removed = n_before - len(df)
        if n_removed > 0:
            logger.info(f"Removed {n_removed} exact duplicate rows ({n_removed/n_before:.2%}).")

    df = df.reset_index(drop=True)
    return df


def run(config_path: str = "config/config.yaml") -> pd.DataFrame:
    config = load_config(config_path)
    logger = get_logger("make_dataset", log_file=Path(config["paths"]["logs_dir"]) / "pipeline.log")

    raw_path = Path(config["paths"]["raw_data"])
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {raw_path}.\n"
            f"Either download the real Kaggle dataset (see README.md) or run:\n"
            f"  python -m src.data.generate_synthetic --output {raw_path}"
        )

    logger.info(f"Loading raw data from {raw_path}")
    df = pd.read_csv(raw_path)
    logger.info(f"Loaded raw data with shape {df.shape}")

    validate_raw_data(df, config["data"]["expected_fraud_rate_max"], logger)
    df = clean_data(df, config["data"]["drop_duplicates"], logger)

    interim_path = Path(config["paths"]["interim_data"])
    interim_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(interim_path, index=False)
    logger.info(f"Saved cleaned data to {interim_path} with shape {df.shape}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    run(args.config)
