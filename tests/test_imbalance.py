import numpy as np
import pandas as pd

from src.features.imbalance import apply_imbalance_strategy, get_class_weight, undersample


def make_imbalanced_data(n=1000, fraud_rate=0.02):
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud
    X = pd.DataFrame({"f1": np.random.randn(n), "f2": np.random.randn(n)})
    y = pd.Series([0] * n_legit + [1] * n_fraud)
    return X, y


def test_class_weight_inversely_proportional():
    _, y = make_imbalanced_data(n=1000, fraud_rate=0.02)
    weights = get_class_weight(y)
    assert weights[1] > weights[0]  # minority class gets a higher weight


def test_undersample_reduces_majority_class():
    X, y = make_imbalanced_data(n=1000, fraud_rate=0.02)
    X_res, y_res = undersample(X, y, ratio=0.5, random_state=42)
    assert (y_res == 1).sum() == (y == 1).sum()  # minority untouched
    assert (y_res == 0).sum() < (y == 0).sum()   # majority reduced
    # ratio=0.5 means minority:majority ~ 1:2
    assert (y_res == 0).sum() == pytest_approx((y_res == 1).sum() / 0.5)


def pytest_approx(x):
    # tiny local helper to avoid importing pytest.approx for one int comparison
    return round(x)


def test_apply_imbalance_strategy_none_returns_unchanged():
    X, y = make_imbalanced_data()
    X_out, y_out, cw = apply_imbalance_strategy(X, y, strategy="none", ratio=0.5, random_state=42)
    assert len(X_out) == len(X)
    assert cw is None


def test_apply_imbalance_strategy_class_weight_returns_dict():
    X, y = make_imbalanced_data()
    X_out, y_out, cw = apply_imbalance_strategy(X, y, strategy="class_weight", ratio=0.5, random_state=42)
    assert isinstance(cw, dict)
    assert len(X_out) == len(X)  # data untouched, only weights computed
