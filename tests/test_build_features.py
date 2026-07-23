import numpy as np
import pandas as pd
import pytest

from src.features.build_features import FraudFeatureEngineer


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "Time": [0, 3600, 90000, 172799],
            "Amount": [0.0, 25.5, 999.99, 12000.0],
            **{f"V{i}": np.random.randn(4) for i in range(1, 29)},
        }
    )


def test_fit_transform_adds_expected_columns(sample_df):
    fe = FraudFeatureEngineer()
    out = fe.fit_transform(sample_df)
    assert "hour_of_day" in out.columns
    assert "is_night" in out.columns
    assert "log_amount" in out.columns
    assert "amount_zscore" in out.columns
    assert "amount_scaled" in out.columns
    assert "time_scaled" in out.columns
    assert "Amount" not in out.columns  # dropped after scaling


def test_is_night_flag_correct(sample_df):
    fe = FraudFeatureEngineer()
    out = fe.fit_transform(sample_df)
    # Time=0 -> hour 0 -> night; Time=90000 -> hour 1 -> still within [0,6) window? check logic directly
    assert out.loc[0, "is_night"] == 1  # hour 0


def test_zero_amount_flagged(sample_df):
    fe = FraudFeatureEngineer()
    out = fe.fit_transform(sample_df)
    assert out.loc[0, "is_zero_amount"] == 1
    assert out.loc[1, "is_zero_amount"] == 0


def test_transform_is_deterministic_given_fit(sample_df):
    fe = FraudFeatureEngineer()
    fe.fit(sample_df)
    out1 = fe.transform(sample_df)
    out2 = fe.transform(sample_df)
    pd.testing.assert_frame_equal(out1, out2)


def test_no_nulls_introduced(sample_df):
    fe = FraudFeatureEngineer()
    out = fe.fit_transform(sample_df)
    assert out.isnull().sum().sum() == 0
