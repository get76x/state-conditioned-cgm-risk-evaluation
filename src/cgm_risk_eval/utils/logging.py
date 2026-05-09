"""Logger and seed helpers used by the runner and scripts."""

from __future__ import annotations

import logging
import os
import random
from typing import Optional

import numpy as np

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """Return a named logger configured once per process.

    Honours the ``CGM_LOG_LEVEL`` environment variable as a default.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False
    requested = (level or os.environ.get("CGM_LOG_LEVEL") or "INFO").upper()
    logger.setLevel(getattr(logging, requested, logging.INFO))
    return logger


def set_seed(seed: int) -> None:
    """Seed Python ``random`` and NumPy for reproducibility.

    PyTorch is intentionally not seeded here to avoid an import dependency.
    Callers that use PyTorch should seed ``torch`` themselves.
    """
    random.seed(seed)
    np.random.seed(seed)
