"""Engineered features computed from a single ``Window``.

These features form the **portable state** feature set described in
``docs/methodology.md`` — features that can plausibly be computed on
multiple datasets without depending on rich annotations specific to one
cohort. They are intentionally simple, interpretable, and easy to audit.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from cgm_risk_eval.features.windows import Window


_PORTABLE_FEATURES: tuple[str, ...] = (
    "g_now",
    "g_mean",
    "g_std",
    "g_min",
    "g_max",
    "g_range",
    "slope_15min",
    "slope_30min",
    "frac_below_70",
    "frac_above_180",
    "missing_fraction",
    "hour_of_day",
    "minute_of_hour",
)


def rolling_summary(values: np.ndarray) -> Mapping[str, float]:
    """Mean / std / min / max / range / fraction-finite of a 1-D array."""
    v = np.asarray(values, dtype=float)
    finite = v[np.isfinite(v)]
    if len(finite) == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan"), "range": float("nan"), "frac_finite": 0.0}
    return {
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "range": float(np.max(finite) - np.min(finite)),
        "frac_finite": float(len(finite) / len(v)),
    }


def _slope(values: np.ndarray, minutes_per_sample: float) -> float:
    v = np.asarray(values, dtype=float)
    mask = np.isfinite(v)
    if mask.sum() < 2:
        return float("nan")
    minutes = (np.arange(len(v)) * minutes_per_sample)[mask]
    yv = v[mask]
    minutes = minutes - minutes.mean()
    denom = float(np.dot(minutes, minutes))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(minutes, yv - yv.mean()) / denom)


def portable_state_features(window: Window) -> dict[str, float]:
    """Compute the portable feature set for one ``Window``.

    Returns a dictionary keyed by feature name. Every value is finite or NaN.
    """
    spec = window.spec
    g = window.lookback_glucose
    summary = rolling_summary(g)

    s15 = _slope(g[-max(2, 15 // max(spec.sampling_minutes, 1)) :], minutes_per_sample=float(spec.sampling_minutes))
    s30 = _slope(g[-max(2, 30 // max(spec.sampling_minutes, 1)) :], minutes_per_sample=float(spec.sampling_minutes))

    finite = g[np.isfinite(g)]
    frac_below = float(np.mean(finite < 70.0)) if len(finite) > 0 else float("nan")
    frac_above = float(np.mean(finite > 180.0)) if len(finite) > 0 else float("nan")

    g_now = float(g[-1]) if len(g) > 0 and np.isfinite(g[-1]) else float("nan")

    ts = window.timestamp
    hour = float(ts.hour)
    minute = float(ts.minute)

    out: dict[str, float] = {
        "g_now": g_now,
        "g_mean": summary["mean"],
        "g_std": summary["std"],
        "g_min": summary["min"],
        "g_max": summary["max"],
        "g_range": summary["range"],
        "slope_15min": s15,
        "slope_30min": s30,
        "frac_below_70": frac_below,
        "frac_above_180": frac_above,
        "missing_fraction": 1.0 - summary["frac_finite"],
        "hour_of_day": hour,
        "minute_of_hour": minute,
    }
    return out


def feature_names() -> tuple[str, ...]:
    """Canonical feature ordering for the portable feature set."""
    return _PORTABLE_FEATURES
