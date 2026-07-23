"""
Main entry point: runs the full pipeline end-to-end, stage by stage.

    python main.py --config config/config.yaml

Each stage is also independently runnable as its own script (see README.md),
which is useful during development/debugging so you don't have to re-run
the whole thing to test one stage.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.data import make_dataset, split_data
from src.models import evaluate, train
from src.utils.config import get_logger, load_config


def main(config_path: str = "config/config.yaml"):
    config = load_config(config_path)
    logger = get_logger("main")

    stages = [
        ("1/4 - Load & validate raw data", lambda: make_dataset.run(config_path)),
        ("2/4 - Split train/val/test", lambda: split_data.run(config_path)),
        ("3/4 - Train & select best model", lambda: train.run(config_path)),
        ("4/4 - Evaluate on test set", lambda: evaluate.run(config_path)),
    ]

    logger.info("=" * 70)
    logger.info(f"Starting fraud detection pipeline: {config['project']['name']}")
    logger.info("=" * 70)

    overall_start = time.time()
    for name, stage_fn in stages:
        logger.info(f"\n>>> STAGE {name}")
        start = time.time()
        stage_fn()
        logger.info(f"<<< Completed in {time.time() - start:.1f}s")

    logger.info("=" * 70)
    logger.info(f"Pipeline finished in {time.time() - overall_start:.1f}s total")
    logger.info(f"Best model saved to: {Path(config['paths']['model_dir']) / 'best_model.joblib'}")
    logger.info(f"Evaluation report: {Path(config['paths']['reports_dir']) / 'evaluation_report.json'}")
    logger.info("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    main(args.config)
