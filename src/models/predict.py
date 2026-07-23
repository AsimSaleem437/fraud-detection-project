"""
Inference module: load the persisted best pipeline and score new,
unlabeled transactions. This is what a real-time or batch scoring service
would import.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.utils.config import get_logger, load_config


class FraudPredictor:
    """Thin, production-friendly wrapper around the persisted sklearn pipeline."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = load_config(config_path)
        self.logger = get_logger("predict")
        model_path = Path(self.config["paths"]["model_dir"]) / "best_model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"No trained model found at {model_path}. Run training first.")
        self.pipeline = joblib.load(model_path)

        report_path = Path(self.config["paths"]["reports_dir"]) / "evaluation_report.json"
        self.threshold = 0.5
        if report_path.exists():
            with open(report_path) as f:
                report = json.load(f)
            self.threshold = report.get("recommended_threshold", 0.5)
        self.logger.info(f"Loaded model. Using decision threshold: {self.threshold:.2f}")

    def predict(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Score a dataframe of transactions (same raw schema as training data,
        minus the Class column) and return fraud probability + flag.
        """
        proba = self.pipeline.predict_proba(transactions)[:, 1]
        result = transactions.copy()
        result["fraud_probability"] = proba
        result["is_fraud_flagged"] = (proba >= self.threshold).astype(int)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, required=True, help="CSV file of transactions to score")
    parser.add_argument("--output", type=str, default="predictions.csv")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    predictor = FraudPredictor(args.config)
    transactions = pd.read_csv(args.input)
    if "Class" in transactions.columns:
        transactions = transactions.drop(columns=["Class"])

    result = predictor.predict(transactions)
    result.to_csv(args.output, index=False)
    print(f"Scored {len(result)} transactions -> {args.output}")
    print(f"Flagged as fraud: {result['is_fraud_flagged'].sum()}")


if __name__ == "__main__":
    main()
