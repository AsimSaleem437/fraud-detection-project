"""
Stage 4 of the pipeline: model training, hyperparameter optimization, and
model selection.

Design decisions worth calling out (an interviewer will ask about these):

1. Primary metric is PR-AUC (average_precision), not accuracy or ROC-AUC.
   With a ~0.17% positive rate, ROC-AUC can look deceptively good because
   the massive number of true negatives dominates the curve. PR-AUC focuses
   on the trade-off that actually matters here: precision vs. recall on the
   rare fraud class.

2. Everything (feature engineering + imbalance handling + model) is wrapped
   in a single scikit-learn (or imbalanced-learn) Pipeline object. This
   guarantees the exact transformation fit on training data is what gets
   applied at inference time, and it lets hyperparameter search cross-
   validate the *whole* pipeline correctly (refitting the scaler/resampler
   on each fold rather than leaking statistics across folds).

3. Resampling (SMOTE / undersampling) happens INSIDE the CV loop via an
   imbalanced-learn Pipeline, never before it. Only class_weight is safe to
   apply outside the CV loop since it never touches the data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline as SklearnPipeline

from src.features.build_features import FraudFeatureEngineer
from src.utils.config import get_logger, load_config

try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def get_model_registry(config: dict, class_weight: dict | None, scale_pos_weight: float, random_state: int):
    """Return {model_name: (estimator, param_grid)} for every model enabled
    in config.yaml. Keeping this as a factory function (not a module-level
    constant) means class_weight/scale_pos_weight can be injected per-run.
    """
    models_cfg = config["models"]
    registry = {}

    if models_cfg["logistic_regression"]["enabled"]:
        registry["logistic_regression"] = (
            LogisticRegression(class_weight=class_weight, random_state=random_state),
            {f"model__{k}": v for k, v in models_cfg["logistic_regression"]["param_grid"].items()},
        )

    if models_cfg["random_forest"]["enabled"]:
        registry["random_forest"] = (
            RandomForestClassifier(class_weight=class_weight, random_state=random_state, n_jobs=-1),
            {f"model__{k}": v for k, v in models_cfg["random_forest"]["param_grid"].items()},
        )

    if models_cfg["gradient_boosting"]["enabled"]:
        # sklearn's GradientBoostingClassifier has no class_weight parameter.
        # When the configured imbalance strategy is class_weight, this model
        # relies purely on whatever resampling would otherwise apply; in
        # practice we recommend pairing GB with 'undersample' or 'smote' in
        # config.yaml rather than 'class_weight'.
        registry["gradient_boosting"] = (
            GradientBoostingClassifier(random_state=random_state),
            {f"model__{k}": v for k, v in models_cfg["gradient_boosting"]["param_grid"].items()},
        )

    if models_cfg["xgboost"]["enabled"]:
        if HAS_XGBOOST:
            registry["xgboost"] = (
                XGBClassifier(
                    scale_pos_weight=scale_pos_weight,
                    random_state=random_state,
                    eval_metric="aucpr",
                    n_jobs=-1,
                ),
                {f"model__{k}": v for k, v in models_cfg["xgboost"]["param_grid"].items()},
            )
        else:
            # Soft-fail: xgboost is a recommended but optional dependency.
            pass

    return registry


def build_pipeline(fe_config: dict, imbalance_strategy: str, sampling_ratio: float, random_state: int, model):
    """Assemble the full pipeline: feature engineering -> (optional resampling) -> model.

    Uses an imbalanced-learn Pipeline (which supports fit_resample steps)
    when the strategy requires resampling and imblearn is available;
    otherwise falls back to a plain sklearn Pipeline.
    """
    steps = [("features", FraudFeatureEngineer(**fe_config))]

    if imbalance_strategy in ("smote", "undersample"):
        if not HAS_IMBLEARN:
            raise ImportError(
                f"imbalance.strategy is '{imbalance_strategy}' but imbalanced-learn "
                f"is not installed. Run `pip install imbalanced-learn` or set the "
                f"strategy to 'class_weight' / 'none' in config.yaml."
            )
        if imbalance_strategy == "smote":
            from imblearn.over_sampling import SMOTE
            steps.append(("resample", SMOTE(sampling_strategy=sampling_ratio, random_state=random_state)))
        else:
            from imblearn.under_sampling import RandomUnderSampler
            steps.append(("resample", RandomUnderSampler(sampling_strategy=sampling_ratio, random_state=random_state)))
        steps.append(("model", model))
        return ImbPipeline(steps)

    steps.append(("model", model))
    return SklearnPipeline(steps)


def run_hyperparameter_search(pipeline, param_grid: dict, X_train, y_train, cv_folds: int,
                               scoring: str, search_type: str, n_iter: int, n_jobs: int,
                               random_state: int, logger):
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    if not param_grid:
        # No hyperparameters to search (shouldn't normally happen) -- just fit.
        pipeline.fit(X_train, y_train)
        return pipeline, {}

    if search_type == "grid":
        search = GridSearchCV(pipeline, param_grid, scoring=scoring, cv=cv, n_jobs=n_jobs, refit=True)
    else:
        search = RandomizedSearchCV(
            pipeline, param_grid, n_iter=n_iter, scoring=scoring, cv=cv,
            n_jobs=n_jobs, random_state=random_state, refit=True,
        )

    search.fit(X_train, y_train)
    logger.info(f"Best CV {scoring}: {search.best_score_:.4f} | Best params: {search.best_params_}")
    return search.best_estimator_, search.best_params_


def run(config_path: str = "config/config.yaml"):
    config = load_config(config_path)
    logger = get_logger("train", log_file=Path(config["paths"]["logs_dir"]) / "pipeline.log")

    target_col = config["project"]["target_column"]
    random_state = config["project"]["random_state"]

    train_df = pd.read_csv(config["paths"]["processed_train"])
    val_df = pd.read_csv(config["paths"]["processed_val"])
    logger.info(f"Train shape: {train_df.shape} | Val shape: {val_df.shape}")

    X_train, y_train = train_df.drop(columns=[target_col]), train_df[target_col]
    X_val, y_val = val_df.drop(columns=[target_col]), val_df[target_col]

    imbalance_cfg = config["imbalance"]
    strategy = imbalance_cfg["strategy"]
    if strategy == "smote" and not HAS_IMBLEARN:
        logger.warning("SMOTE requested but imbalanced-learn not installed; falling back to 'class_weight'.")
        strategy = "class_weight"
    if strategy == "undersample" and not HAS_IMBLEARN:
        logger.warning("Undersampling requested but imbalanced-learn not installed; falling back to 'class_weight'.")
        strategy = "class_weight"

    class_weight = None
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    if strategy == "class_weight":
        class_weight = "balanced"

    registry = get_model_registry(config, class_weight, scale_pos_weight, random_state)
    logger.info(f"Models to train: {list(registry.keys())}")

    training_cfg = config["training"]
    fe_config = config["feature_engineering"]

    results = []
    fitted_pipelines = {}

    for name, (model, param_grid) in registry.items():
        logger.info(f"--- Training {name} ---")
        pipeline = build_pipeline(fe_config, strategy, imbalance_cfg["sampling_ratio"], random_state, model)

        best_pipeline, best_params = run_hyperparameter_search(
            pipeline, param_grid, X_train, y_train,
            cv_folds=training_cfg["cv_folds"], scoring=training_cfg["scoring"],
            search_type=training_cfg["search_type"], n_iter=training_cfg["n_iter"],
            n_jobs=training_cfg["n_jobs"], random_state=random_state, logger=logger,
        )

        val_proba = best_pipeline.predict_proba(X_val)[:, 1]
        val_ap = average_precision_score(y_val, val_proba)
        logger.info(f"{name} | Validation PR-AUC (average precision): {val_ap:.4f}")

        results.append({"model": name, "val_pr_auc": val_ap, "best_params": best_params})
        fitted_pipelines[name] = best_pipeline

    results_df = pd.DataFrame(results).sort_values("val_pr_auc", ascending=False).reset_index(drop=True)
    logger.info(f"\nModel comparison (sorted by validation PR-AUC):\n{results_df[['model', 'val_pr_auc']]}")

    best_model_name = results_df.iloc[0]["model"]
    best_pipeline = fitted_pipelines[best_model_name]
    logger.info(f"Selected best model: {best_model_name}")

    model_dir = Path(config["paths"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, model_dir / "best_model.joblib")
    joblib.dump(fitted_pipelines, model_dir / "all_models.joblib")

    with open(model_dir / "training_results.json", "w") as f:
        json.dump(
            {
                "best_model": best_model_name,
                "results": results_df.to_dict(orient="records"),
                "imbalance_strategy_used": strategy,
            },
            f,
            indent=2,
            default=str,
        )

    logger.info(f"Saved best model to {model_dir / 'best_model.joblib'}")
    return best_pipeline, results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    run(args.config)
