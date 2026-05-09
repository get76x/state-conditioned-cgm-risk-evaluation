"""Simple uncertainty-interval helpers.

These are placeholders. Anything more sophisticated (heteroscedastic,
state-conditioned, evidential, Bayesian) is intentionally out of scope here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class UncertaintyInterval:
    """Symmetric prediction interval."""

    lower: np.ndarray
    upper: np.ndarray
    coverage_target: float

    @property
    def width(self) -> np.ndarray:
        return self.upper - self.lower


def naive_residual_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    coverage_target: float = 0.9,
) -> float:
    """Quantile of absolute residuals at the requested coverage.

    Returns a single scalar ``q`` such that ``[y_pred - q, y_pred + q]`` is a
    naive prediction interval. This is **not** a calibrated procedure; it is
    a back-of-envelope reference for plots and report sanity checks.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if not 0.0 < coverage_target < 1.0:
        raise ValueError("coverage_target must be in (0, 1)")
    res = np.abs(y_true - y_pred)
    res = res[np.isfinite(res)]
    if len(res) == 0:
        return float("nan")
    return float(np.quantile(res, coverage_target))
