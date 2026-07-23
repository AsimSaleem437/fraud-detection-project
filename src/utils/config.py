"""
Utility helpers for loading configuration and setting up consistent logging
across the entire pipeline. Every script in this project imports from here
instead of re-implementing logging/config parsing.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path = "config/config.yaml") -> dict[str, Any]:
    """Load the YAML config file and resolve all relative paths to absolute ones.

    Parameters
    ----------
    config_path: str | Path
        Path to the YAML config, relative to project root or absolute.

    Returns
    -------
    dict
        Parsed configuration with an added '_root' key pointing at project root.
    """
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    config["_root"] = str(PROJECT_ROOT)

    # Resolve every entry under "paths" to an absolute path so scripts can be
    # run from any working directory without breaking.
    for key, value in config.get("paths", {}).items():
        config["paths"][key] = str(PROJECT_ROOT / value)

    return config


def get_logger(name: str, log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Create a logger that writes to both stdout and (optionally) a file.

    Using a shared logger factory keeps log formatting consistent everywhere,
    which matters a lot once you're debugging a failed pipeline run at 2am.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        # Avoid duplicate handlers if get_logger() is called more than once
        # for the same name (common when re-running notebook cells).
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
