"""
Class imbalance handling.

With ~0.17% fraud, a naive classifier that always predicts "legit" scores
99.8% accuracy while being completely useless -- the textbook case for why
accuracy is the wrong metric and why imbalance needs explicit handling.

CRITICAL RULE enforced throughout this project: resampling (undersample /
SMOTE) is applied to the TRAINING split only, after the train/val/test split
has already happened. Applying it before splitting, or to val/test, leaks
information and produces wildly over-optimistic metrics. class_weight is the
one exception that is inherently safe to use anywhere, since it doesn't
touch the data itself, only the loss function.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import get_logger

logger = get_logger("imbalance")


def get_class_weight(y: pd.Series) -> dict:
    """Compute balanced class weights: inverse frequency, matching sklearn's
    'balanced' heuristic but returned explicitly so it can be logged/inspected.
    """
    counts = y.value_counts()
    n = len(y)
    n_classes = len(counts)
    weights = {cls: n / (n_classes * count) for cls, count in counts.items()}
    return weights


def undersample(X: pd.DataFrame, y: pd.Series, ratio: float, random_state: int):
    """Random undersampling of the majority class.

    Simple, fast, no synthetic data -- but throws away potentially useful
    majority-class examples. Good baseline to compare against SMOTE.
    """
    df = X.copy()
    df["_target"] = y.values

    minority = df[df["_target"] == 1]
    majority = df[df["_target"] == 0]

    n_minority = len(minority)
    n_majority_target = int(n_minority / ratio)
    majority_sampled = majority.sample(n=min(n_majority_target, len(majority)), random_state=random_state)

    balanced = pd.concat([minority, majority_sampled]).sample(frac=1.0, random_state=random_state)
    y_out = balanced.pop("_target")
    logger.info(f"Undersampled majority class from {len(majority)} to {len(majority_sampled)} rows.")
    return balanced.reset_index(drop=True), y_out.reset_index(drop=True)


def smote_oversample(X: pd.DataFrame, y: pd.Series, ratio: float, random_state: int):
    """SMOTE oversampling of the minority class (synthetic minority
    over-sampling technique). Falls back gracefully with a clear message if
    imbalanced-learn isn't installed, since it's an optional dependency.
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError as e:
        raise ImportError(
            "imbalanced-learn is not installed. Install it with "
            "`pip install imbalanced-learn` to use the 'smote' strategy, "
            "or switch imbalance.strategy in config.yaml to 'class_weight' "
            "or 'undersample'."
        ) from e

    sm = SMOTE(sampling_strategy=ratio, random_state=random_state)
    X_res, y_res = sm.fit_resample(X, y)
    logger.info(f"SMOTE: training set grew from {len(X)} to {len(X_res)} rows.")
    return X_res, y_res


def apply_imbalance_strategy(
    X: pd.DataFrame, y: pd.Series, strategy: str, ratio: float, random_state: int
):
    """Dispatch to the configured imbalance-handling strategy.

    Returns (X_resampled, y_resampled, class_weight_dict_or_None).
    class_weight is returned separately because it needs to be passed into
    the model constructor, not applied to the data.
    """
    if strategy == "none":
        return X, y, None
    elif strategy == "class_weight":
        return X, y, get_class_weight(y)
    elif strategy == "undersample":
        X_res, y_res = undersample(X, y, ratio, random_state)
        return X_res, y_res, None
    elif strategy == "smote":
        X_res, y_res = smote_oversample(X, y, ratio, random_state)
        return X_res, y_res, None
    else:
        raise ValueError(f"Unknown imbalance strategy: {strategy}")
