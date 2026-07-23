"""
Stage 2 of the pipeline: feature engineering.

The V1-V28 columns are already PCA-transformed and anonymized by the
dataset's original authors, so we leave them untouched (further transforming
already-orthogonal PCA components adds no signal and only hurts
interpretability). All engineering effort goes into the two raw, human
interpretable columns we do have: Time and Amount.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler

from src.utils.config import load_config, get_logger


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """A scikit-learn-compatible transformer for fraud feature engineering.

    Implemented as a proper Transformer (fit/transform) rather than a bare
    function so it can be dropped straight into an sklearn Pipeline
    alongside the model, guaranteeing the exact same transformation is
    applied at training and inference time (no train/serve skew).
    """

    def __init__(
        self,
        scale_amount: bool = True,
        scale_time: bool = True,
        create_time_features: bool = True,
        create_amount_features: bool = True,
        drop_original_time: bool = False,
    ):
        self.scale_amount = scale_amount
        self.scale_time = scale_time
        self.create_time_features = create_time_features
        self.create_amount_features = create_amount_features
        self.drop_original_time = drop_original_time

    def fit(self, X: pd.DataFrame, y=None):
        X = X.copy()

        # RobustScaler is preferred over StandardScaler here because Amount
        # is heavily right-skewed with extreme outliers (legitimate large
        # purchases) that would otherwise dominate a mean/std scaler.
        if self.scale_amount:
            self.amount_scaler_ = RobustScaler()
            self.amount_scaler_.fit(X[["Amount"]])

        if self.scale_time:
            self.time_scaler_ = RobustScaler()
            self.time_scaler_.fit(X[["Time"]])

        if self.create_amount_features:
            log_amount = np.log1p(X["Amount"])
            self.log_amount_mean_ = log_amount.mean()
            self.log_amount_std_ = log_amount.std() if log_amount.std() > 0 else 1.0

        self.feature_names_out_ = None  # set on first transform call
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        if self.create_time_features:
            # Time = seconds elapsed since the first transaction in the
            # dataset. Converting to hour-of-day captures the well known
            # fraud pattern of unusual activity during off-peak hours.
            seconds_in_day = 24 * 3600
            hour_of_day = (X["Time"] % seconds_in_day) / 3600
            X["hour_of_day"] = hour_of_day
            X["is_night"] = ((hour_of_day < 6) | (hour_of_day >= 22)).astype(int)

        if self.create_amount_features:
            X["log_amount"] = np.log1p(X["Amount"])
            X["amount_zscore"] = (X["log_amount"] - self.log_amount_mean_) / self.log_amount_std_
            X["is_zero_amount"] = (X["Amount"] == 0).astype(int)

        if self.scale_amount:
            X["amount_scaled"] = self.amount_scaler_.transform(X[["Amount"]])
            X = X.drop(columns=["Amount"])

        if self.scale_time:
            X["time_scaled"] = self.time_scaler_.transform(X[["Time"]])

        if self.drop_original_time and "Time" in X.columns:
            X = X.drop(columns=["Time"])

        self.feature_names_out_ = list(X.columns)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)


def build_features_from_config(config_path: str = "config/config.yaml"):
    """Convenience entry point used by the CLI / Makefile target.

    Loads the interim cleaned data, fits the feature engineer, and writes
    the transformed dataset back out. Note: in the *real* training pipeline
    (see src/models/train.py) the FraudFeatureEngineer is fit ONLY on the
    training split, then applied to val/test, to avoid data leakage. This
    standalone function is provided mainly for exploration / notebooks.
    """
    config = load_config(config_path)
    logger = get_logger("build_features", log_file=Path(config["paths"]["logs_dir"]) / "pipeline.log")

    interim_path = Path(config["paths"]["interim_data"])
    df = pd.read_csv(interim_path)
    logger.info(f"Loaded interim data with shape {df.shape}")

    fe_config = config["feature_engineering"]
    engineer = FraudFeatureEngineer(**fe_config)
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_transformed = engineer.fit_transform(X)
    X_transformed["Class"] = y.values

    logger.info(f"Feature engineered dataset shape: {X_transformed.shape}")
    logger.info(f"New columns created: {set(X_transformed.columns) - set(df.columns)}")

    return X_transformed, engineer


if __name__ == "__main__":
    build_features_from_config()
