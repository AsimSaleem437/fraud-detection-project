"""
Stage 3 of the pipeline: train / validation / test splitting.

Two strategies are supported:

1. "stratified" - classic random split, stratified on the target so that all
   three splits keep the same (tiny) fraud rate. Standard practice for
   benchmarking against the literature on this dataset.

2. "time_based" - split chronologically using the "Time" column, training on
   earlier transactions and evaluating on later ones. This is closer to how
   the model would actually be used in production (never train on the
   future to predict the past) and is worth reporting alongside the
   stratified split to show awareness of temporal leakage.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import load_config, get_logger


def stratified_split(df: pd.DataFrame, target_col: str, test_size: float, val_size: float, random_state: int):
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df[target_col], random_state=random_state
    )
    # val_size is expressed relative to the *original* dataset in the config,
    # so re-derive the fraction of train_val it corresponds to.
    relative_val_size = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=relative_val_size, stratify=train_val[target_col], random_state=random_state
    )
    return train, val, test


def time_based_split(df: pd.DataFrame, time_col: str, test_size: float, val_size: float):
    df_sorted = df.sort_values(time_col).reset_index(drop=True)
    n = len(df_sorted)
    n_test = int(n * test_size)
    n_val = int(n * val_size)
    n_train = n - n_test - n_val

    train = df_sorted.iloc[:n_train]
    val = df_sorted.iloc[n_train:n_train + n_val]
    test = df_sorted.iloc[n_train + n_val:]
    return train, val, test


def run(config_path: str = "config/config.yaml"):
    config = load_config(config_path)
    logger = get_logger("split_data", log_file=Path(config["paths"]["logs_dir"]) / "pipeline.log")

    interim_path = Path(config["paths"]["interim_data"])
    df = pd.read_csv(interim_path)
    logger.info(f"Loaded interim data with shape {df.shape} for splitting")

    split_cfg = config["split"]
    target_col = config["project"]["target_column"]
    random_state = config["project"]["random_state"]

    if split_cfg["strategy"] == "stratified":
        train, val, test = stratified_split(
            df, target_col, split_cfg["test_size"], split_cfg["val_size"], random_state
        )
    elif split_cfg["strategy"] == "time_based":
        train, val, test = time_based_split(df, "Time", split_cfg["test_size"], split_cfg["val_size"])
    else:
        raise ValueError(f"Unknown split strategy: {split_cfg['strategy']}")

    for name, split in [("train", train), ("val", val), ("test", test)]:
        fraud_rate = split[target_col].mean()
        logger.info(f"{name}: {len(split)} rows, fraud rate {fraud_rate:.4%}")

    Path(config["paths"]["processed_train"]).parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(config["paths"]["processed_train"], index=False)
    val.to_csv(config["paths"]["processed_val"], index=False)
    test.to_csv(config["paths"]["processed_test"], index=False)

    logger.info("Saved train/val/test splits to data/processed/")
    return train, val, test


if __name__ == "__main__":
    run()
