"""Conformal-prediction scaffold (split conformal for regression).

This module is intentionally a **scaffold**. It exposes a minimal split
conformal regressor and is not claimed to be a validated implementation of
any particular conformal method. For class-conditional / Mondrian variants
appropriate to imbalanced binary risk targets, additional design and review
would be required.

Reference: Vovk, Gammerman, Shafer, *Algorithmic Learning in a Random World*,
Springer 2005.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class SplitConformalRegressor:
    """Split conformal regressor for absolute residuals.

    Usage
    -----
    >>> scr = SplitConformalRegressor(alpha=0.1)
    >>> scr.calibrate(y_true_calib, y_pred_calib)
    >>> lo, hi = scr.predict_interval(y_pred_test)
    """

    alpha: float = 0.1
    _q: Optional[float] = None

    def calibrate(self, y_true: np.ndarray, y_pred: np.ndarray) -> "SplitConformalRegressor":
        """Compute the conformal quantile from a calibration split."""
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        if y_true.shape != y_pred.shape:
            raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
        residuals = np.abs(y_true - y_pred)
        residuals = residuals[np.isfinite(residuals)]
        if len(residuals) == 0:
            raise ValueError("No finite residuals available for calibration.")
        n = len(residuals)
        level = float(np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        level = min(max(level, 0.0), 1.0)
        self._q = float(np.quantile(residuals, level))
        return self

    def predict_interval(self, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lower, upper)`` arrays of the same shape as ``y_pred``."""
        if self._q is None:
            raise RuntimeError("Call calibrate(...) before predict_interval(...).")
        y_pred = np.asarray(y_pred, dtype=float)
        return y_pred - self._q, y_pred + self._q

    def is_calibrated(self) -> bool:
        return self._q is not None
