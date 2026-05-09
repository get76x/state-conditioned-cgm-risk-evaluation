"""Risk-event labels and discrimination metrics."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from cgm_risk_eval.features.windows import Window


def threshold_event_label(
    future_segment: np.ndarray,
    *,
    direction: Literal["below", "above"],
    threshold_mg_dl: float,
) -> int:
    """Return 1 if ``future_segment`` crosses the threshold, else 0.

    NaNs are ignored. Returns ``-1`` if the entire segment is NaN, signaling
    "label undefined" — callers should drop such rows before computing
    discrimination metrics.
    """
    seg = np.asarray(future_segment, dtype=float)
    seg = seg[np.isfinite(seg)]
    if len(seg) == 0:
        return -1
    if direction == "below":
        return int(np.min(seg) < threshold_mg_dl)
    if direction == "above":
        return int(np.max(seg) > threshold_mg_dl)
    raise ValueError(f"direction must be 'below' or 'above', got {direction!r}")


def incident_event_label(
    window: Window,
    *,
    direction: Literal["below", "above"],
    threshold_mg_dl: float,
    horizon_minutes: int,
    require_incident: bool = True,
) -> int:
    """Compute the (incident) event label for a single window.

    Parameters
    ----------
    window:
        A ``Window`` whose ``future_glucose`` covers ``horizon_minutes``.
    direction:
        ``"below"`` for hypoglycemia, ``"above"`` for hyperglycemia.
    threshold_mg_dl:
        Threshold in mg/dL.
    horizon_minutes:
        Horizon in minutes. Must be present in ``window.spec.horizons_minutes``.
    require_incident:
        If True, the window is excluded (returned as ``-1``) when the patient
        is already past the threshold at prediction time. This is the
        recommended behavior for hypoglycemia per ``docs/evaluation-protocol.md``.
    """
    seg = window.horizon_segment(horizon_minutes)
    g_now = float(window.lookback_glucose[-1]) if len(window.lookback_glucose) > 0 else float("nan")
    if require_incident and np.isfinite(g_now):
        if direction == "below" and g_now < threshold_mg_dl:
            return -1
        if direction == "above" and g_now > threshold_mg_dl:
            return -1
    return threshold_event_label(seg, direction=direction, threshold_mg_dl=threshold_mg_dl)


def _aligned_binary(y_true: Sequence[int], y_score: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    if y.shape != s.shape:
        raise ValueError(f"shape mismatch: {y.shape} vs {s.shape}")
    mask = (y >= 0) & np.isfinite(s)
    return y[mask].astype(int), s[mask]


def auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Area under the ROC curve. Returns NaN when only one class is present."""
    y, s = _aligned_binary(y_true, y_score)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def auprc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Area under the precision-recall curve."""
    y, s = _aligned_binary(y_true, y_score)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))
