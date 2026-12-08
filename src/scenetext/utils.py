from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import yaml


def get_logger(name: str = "scenetext") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file and return it as a dict.

    Raises:
        FileNotFoundError: if the file does not exist.
        RuntimeError: if the YAML is malformed or is not a mapping.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found: {path}") from None
    except yaml.YAMLError as exc:
        raise RuntimeError(
            f"Failed to parse YAML file '{path}': {exc}\nPlease check the file for syntax errors."
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError(
            f"Expected a YAML mapping (key: value pairs) in '{path}', got {type(data).__name__!r}."
        )
    return data


def seed_everything(seed: int) -> None:
    """Seed all available random number generators.

    This is a no-op for numpy/torch if those libraries are not installed.
    """
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
