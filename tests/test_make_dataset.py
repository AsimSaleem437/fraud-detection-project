import numpy as np
import pandas as pd
import pytest

from src.data.make_dataset import DataValidationError, clean_data, validate_raw_data
from src.utils.config import get_logger

logger = get_logger("test")


def make_valid_df(n=100, fraud_rate=0.05):
    n_fraud = int(n * fraud_rate)
    df = pd.DataFrame({f"V{i}": np.random.randn(n) for i in range(1, 29)})
    df["Time"] = np.arange(n)
    df["Amount"] = np.random.uniform(0, 500, n)
    df["Class"] = [1] * n_fraud + [0] * (n - n_fraud)
    return df


def test_validate_raw_data_passes_on_valid_data():
    df = make_valid_df()
    validate_raw_data(df, expected_fraud_rate_max=0.5, logger=logger)  # should not raise


def test_validate_raw_data_raises_on_missing_columns():
    df = make_valid_df().drop(columns=["V1"])
    with pytest.raises(DataValidationError):
        validate_raw_data(df, expected_fraud_rate_max=0.5, logger=logger)


def test_validate_raw_data_raises_on_invalid_class_values():
    df = make_valid_df()
    df.loc[0, "Class"] = 2
    with pytest.raises(DataValidationError):
        validate_raw_data(df, expected_fraud_rate_max=0.5, logger=logger)


def test_validate_raw_data_raises_on_empty_df():
    with pytest.raises(DataValidationError):
        validate_raw_data(pd.DataFrame(), expected_fraud_rate_max=0.5, logger=logger)


def test_clean_data_removes_duplicates():
    df = make_valid_df(n=50)
    df_with_dupes = pd.concat([df, df.iloc[:10]], ignore_index=True)
    cleaned = clean_data(df_with_dupes, drop_duplicates=True, logger=logger)
    assert len(cleaned) == 50


def test_clean_data_keeps_duplicates_if_disabled():
    df = make_valid_df(n=50)
    df_with_dupes = pd.concat([df, df.iloc[:10]], ignore_index=True)
    cleaned = clean_data(df_with_dupes, drop_duplicates=False, logger=logger)
    assert len(cleaned) == 60
