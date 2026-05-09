"""Calibration metrics for probabilistic risk estimates.

Brier score is treated as a primary probabilistic endpoint because it is a
proper scoring rule. ECE is reported as a secondary scalar summary; binning
choices affect ECE, so reliability curves are the primary diagnostic.
Calibration intercept and slope are computed via logistic regression of the
binary outcome on the model's logit, following Huang et al. (JAMIA, 2020).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from cgm_risk_eval.calibration.reliability import reliability_curve


def _aligned(y_true: np.ndarray, prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prob, dtype=float)
    if y.shape != p.shape:
        raise ValueError(f"shape mismatch: {y.shape} vs {p.shape}")
    mask = (y >= 0) & np.isfinite(p)
    return y[mask].astype(int), np.clip(p[mask], 0.0, 1.0)


def brier_score(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Mean squared error between predicted probabilities and observed outcomes."""
    y, p = _aligned(y_true, prob)
    if len(y) == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def brier_skill_score(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Brier skill score relative to the prevalence-only baseline.

    BSS = 1 - Brier(model) / Brier(prevalence). Equals 0 for the prevalence
    baseline, 1 for perfect, < 0 for worse than prevalence.
    """
    y, p = _aligned(y_true, prob)
    if len(y) == 0:
        return float("nan")
    prev = float(np.mean(y))
    bs_model = float(np.mean((p - y) ** 2))
    bs_ref = float(np.mean((prev - y) ** 2))
    if bs_ref == 0.0:
        return float("nan")
    return float(1.0 - bs_model / bs_ref)


def expected_calibration_error(
    y_true: np.ndarray,
    prob: np.ndarray,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> float:
    """Expected calibration error.

    ECE is sensitive to ``n_bins`` and ``strategy``. Report alongside a
    reliability curve.
    """
    y, p = _aligned(y_true, prob)
    if len(y) == 0:
        return float("nan")
    rc = reliability_curve(p, y, n_bins=n_bins, strategy=strategy)
    n_total = int(rc.bin_counts.sum())
    if n_total == 0:
        return float("nan")
    weights = rc.bin_counts / n_total
    diffs = np.abs(rc.bin_mean_predicted - rc.bin_mean_observed)
    diffs = np.where(np.isfinite(diffs), diffs, 0.0)
    return float(np.sum(weights * diffs))


@dataclass
class CalibrationFit:
    intercept: float
    slope: float
    n_used: int


def calibration_intercept_slope(
    y_true: np.ndarray,
    prob: np.ndarray,
    *,
    eps: float = 1e-6,
) -> CalibrationFit:
    """Calibration intercept and slope.

    Fit ``logit(P) = intercept + slope * logit(p)`` via logistic regression.
    A perfectly calibrated model has intercept = 0 and slope = 1.
    """
    y, p = _aligned(y_true, prob)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return CalibrationFit(intercept=float("nan"), slope=float("nan"), n_used=int(len(y)))
    p = np.clip(p, eps, 1.0 - eps)
    logit = np.log(p / (1.0 - p)).reshape(-1, 1)
    model = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    model.fit(logit, y)
    return CalibrationFit(
        intercept=float(model.intercept_[0]),
        slope=float(model.coef_[0][0]),
        n_used=int(len(y)),
    )
