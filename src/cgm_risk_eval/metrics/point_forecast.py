"""Point-forecast metrics."""

from __future__ import annotations

import numpy as np


def _aligned(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[mask], y_pred[mask]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error in the same units as ``y_true``."""
    yt, yp = _aligned(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    yt, yp = _aligned(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.mean(np.abs(yt - yp)))


def median_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Median absolute error."""
    yt, yp = _aligned(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.median(np.abs(yt - yp)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, *, eps_mg_dl: float = 1.0) -> float:
    """Mean absolute percentage error.

    MAPE is unstable near zero. CGM glucose is bounded away from zero, but
    we still clip the denominator at ``eps_mg_dl`` to avoid divide-by-zero
    surprises in tests or simulations.
    """
    yt, yp = _aligned(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    denom = np.maximum(np.abs(yt), eps_mg_dl)
    return float(np.mean(np.abs(yt - yp) / denom) * 100.0)
