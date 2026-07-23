"""
Stage 5 of the pipeline: final evaluation on the untouched test set, plus
decision-threshold optimization.

A model's default 0.5 probability threshold is almost never the right
operating point for a rare-event problem like fraud. This module sweeps
thresholds and picks the one that either (a) maximizes F1, or (b) minimizes
expected business cost, using the false_negative_cost / false_positive_cost
figures from config.yaml. Both are reported so a business stakeholder can
choose the actual production threshold.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.utils.config import get_logger, load_config


def sweep_thresholds(y_true, y_proba, metric: str = "f1"):
    """Try a fine grid of thresholds and return the one that's best per `metric`."""
    thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold, best_score = 0.5, -np.inf
    records = []

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        records.append({"threshold": t, "f1": f1})
        if metric == "f1" and f1 > best_score:
            best_score, best_threshold = f1, t

    return best_threshold, pd.DataFrame(records)


def cost_optimal_threshold(y_true, y_proba, fn_cost: float, fp_cost: float):
    """Find the threshold that minimizes total expected business cost:
    cost = FN * fn_cost + FP * fp_cost
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold, best_cost = 0.5, np.inf
    records = []

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        cost = fn * fn_cost + fp * fp_cost
        records.append({"threshold": t, "cost": cost, "fp": fp, "fn": fn})
        if cost < best_cost:
            best_cost, best_threshold = cost, t

    return best_threshold, best_cost, pd.DataFrame(records)


def plot_pr_roc_curves(y_true, y_proba, figures_dir: Path):
    figures_dir.mkdir(parents=True, exist_ok=True)

    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    fpr, tpr, _ = roc_curve(y_true, y_proba)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(recall, precision, color="#c0392b")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title(f"Precision-Recall Curve (PR-AUC = {average_precision_score(y_true, y_proba):.4f})")
    axes[0].grid(alpha=0.3)

    axes[1].plot(fpr, tpr, color="#2980b9")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title(f"ROC Curve (AUC = {roc_auc_score(y_true, y_proba):.4f})")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(figures_dir / "pr_roc_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, figures_dir: Path, threshold: float):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Reds")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legit", "Fraud"])
    ax.set_yticklabels(["Legit", "Fraud"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix @ threshold={threshold:.2f}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black", fontsize=12)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def run(config_path: str = "config/config.yaml"):
    config = load_config(config_path)
    logger = get_logger("evaluate", log_file=Path(config["paths"]["logs_dir"]) / "pipeline.log")

    target_col = config["project"]["target_column"]
    model_dir = Path(config["paths"]["model_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])

    pipeline = joblib.load(model_dir / "best_model.joblib")
    test_df = pd.read_csv(config["paths"]["processed_test"])
    X_test, y_test = test_df.drop(columns=[target_col]), test_df[target_col]

    logger.info(f"Evaluating on held-out test set: {X_test.shape}")
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # --- Metrics at the default 0.5 threshold ---
    y_pred_default = (y_proba >= 0.5).astype(int)
    pr_auc = average_precision_score(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    f1_default = f1_score(y_test, y_pred_default)

    logger.info(f"PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f} | F1@0.5: {f1_default:.4f}")

    # --- Threshold optimization ---
    eval_cfg = config["evaluation"]
    best_f1_threshold, threshold_sweep_df = sweep_thresholds(y_test, y_proba, metric=eval_cfg["threshold_metric"])

    cost_cfg = eval_cfg["business_costs"]
    best_cost_threshold, best_cost, cost_sweep_df = cost_optimal_threshold(
        y_test, y_proba, cost_cfg["false_negative_cost"], cost_cfg["false_positive_cost"]
    )

    logger.info(f"Best F1 threshold: {best_f1_threshold:.2f}")
    logger.info(f"Best cost-minimizing threshold: {best_cost_threshold:.2f} (expected cost: ${best_cost:,.0f})")

    # --- Final report using the cost-optimal threshold as the recommended operating point ---
    y_pred_final = (y_proba >= best_cost_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_final).ravel()
    precision_final = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_final = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_final = f1_score(y_test, y_pred_final)

    report = {
        "test_set_size": int(len(y_test)),
        "test_fraud_count": int(y_test.sum()),
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "f1_at_0.5": float(f1_default),
        "recommended_threshold": float(best_cost_threshold),
        "metrics_at_recommended_threshold": {
            "precision": float(precision_final),
            "recall": float(recall_final),
            "f1": float(f1_final),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_negatives": int(tn),
            "expected_business_cost": float(best_cost),
        },
        "best_f1_threshold": float(best_f1_threshold),
    }

    logger.info(json.dumps(report, indent=2, default=str))

    reports_dir = Path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)

    plot_pr_roc_curves(y_test, y_proba, figures_dir)
    plot_confusion_matrix(y_test, y_pred_final, figures_dir, best_cost_threshold)
    logger.info(f"Saved evaluation report and figures to {reports_dir}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    run(args.config)
