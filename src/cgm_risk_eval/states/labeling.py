"""State labeling.

Each prediction window is annotated with one or more state tags computed from
its lookback window ending at prediction time ``t``. Tags are non-exclusive
(a single window can be tagged with several at once). Capability-dependent
tags (post-meal, post-activity, warm-up) are silently omitted when the source
data does not provide the relevant column.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from cgm_risk_eval.states.definitions import StateDefinitions


@dataclass
class StateLabels:
    """State tags assigned to a single window."""

    timestamp: pd.Timestamp
    patient_id: str
    tags: list[str] = field(default_factory=list)
    slope_mg_dl_per_min: Optional[float] = None
    rolling_sd_mg_dl: Optional[float] = None
    missing_fraction: Optional[float] = None

    def has_tag(self, tag: str) -> bool:
        return tag in self.tags

    def to_record(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "patient_id": self.patient_id,
            "tags": ",".join(self.tags),
            "slope_mg_dl_per_min": self.slope_mg_dl_per_min,
            "rolling_sd_mg_dl": self.rolling_sd_mg_dl,
            "missing_fraction": self.missing_fraction,
        }


def _compute_slope(values: np.ndarray, minutes_per_sample: float) -> Optional[float]:
    """Return slope in mg/dL per minute over ``values``.

    Uses ordinary least squares against equally spaced minute offsets. Returns
    ``None`` if fewer than two non-NaN samples are available.
    """
    v = np.asarray(values, dtype=float)
    mask = np.isfinite(v)
    if mask.sum() < 2:
        return None
    n = len(v)
    minutes = np.arange(n) * float(minutes_per_sample)
    minutes = minutes[mask]
    yv = v[mask]
    minutes = minutes - minutes.mean()
    denom = float(np.dot(minutes, minutes))
    if denom == 0.0:
        return None
    return float(np.dot(minutes, yv - yv.mean()) / denom)


def _is_overnight(hour: int, start: int, end: int) -> bool:
    """True if local-time ``hour`` falls in the overnight window ``[start, end)``.

    Wraps across midnight when ``start > end``.
    """
    if start <= end:
        return start <= hour < end
    return hour >= start or hour < end


def label_lookback_window(
    window: pd.DataFrame,
    *,
    patient_id: str,
    timestamp: pd.Timestamp,
    defs: StateDefinitions,
    sampling_minutes: int = 5,
) -> StateLabels:
    """Compute state tags for one lookback window.

    Parameters
    ----------
    window:
        A dataframe sorted by ``timestamp`` containing at minimum
        ``glucose_value``. Optional columns recognized: ``carbs``,
        ``activity``, ``sensor_quality``, ``missing_flag``.
    patient_id:
        Identifier echoed back into the result.
    timestamp:
        The "now" time ``t`` for which the window was assembled.
    defs:
        State-definition thresholds.
    sampling_minutes:
        Cadence of the window. Used for slope and rolling-SD computations.
    """
    tags: list[str] = []

    g = window["glucose_value"].to_numpy(dtype=float) if "glucose_value" in window.columns else np.array([])

    slope_min = max(1, int(defs.slope_window_minutes // max(sampling_minutes, 1)))
    slope_segment = g[-slope_min:] if len(g) >= slope_min else g
    slope = _compute_slope(slope_segment, minutes_per_sample=float(sampling_minutes))

    if slope is not None:
        if abs(slope) <= defs.slope.stable_max_abs_slope:
            tags.append("stable")
        if defs.slope.rising_min_slope <= slope < defs.slope.rapid_rise_min_slope:
            tags.append("rising")
        if defs.slope.falling_max_slope >= slope > defs.slope.rapid_fall_max_slope:
            tags.append("falling")
        if slope >= defs.slope.rapid_rise_min_slope:
            tags.append("rapid_rise")
        if slope <= defs.slope.rapid_fall_max_slope:
            tags.append("rapid_fall")

    var_min = max(1, int(defs.variability.window_minutes // max(sampling_minutes, 1)))
    var_segment = g[-var_min:] if len(g) >= var_min else g
    finite = var_segment[np.isfinite(var_segment)]
    rolling_sd: Optional[float] = float(np.std(finite, ddof=1)) if len(finite) >= 2 else None
    if rolling_sd is not None and rolling_sd > defs.variability.high_threshold_sd_mg_dl:
        tags.append("high_variability")

    rc_min = max(1, int(defs.risk_context.lookback_minutes // max(sampling_minutes, 1)))
    rc_segment = g[-rc_min:] if len(g) >= rc_min else g
    rc_finite = rc_segment[np.isfinite(rc_segment)]
    if len(rc_finite) > 0:
        if defs.risk_context.enabled_hypo and float(np.min(rc_finite)) < defs.risk_context.hypo_threshold_mg_dl:
            tags.append("hypo_recent")
            tags.append("post_hypo_recovery")
        if defs.risk_context.enabled_hyper and float(np.max(rc_finite)) > defs.risk_context.hyper_threshold_mg_dl:
            tags.append("hyper_recent")

    if "carbs" in window.columns:
        post_meal_min = max(1, int(defs.meal.post_meal_minutes // max(sampling_minutes, 1)))
        c_segment = window["carbs"].tail(post_meal_min).to_numpy(dtype=float, na_value=0.0)
        if np.nansum(c_segment) >= defs.meal.min_carbs_grams:
            tags.append("post_meal")

    if "activity" in window.columns:
        act_min = max(1, int(defs.activity.post_activity_minutes // max(sampling_minutes, 1)))
        a_segment = window["activity"].tail(act_min).to_numpy(dtype=float, na_value=0.0)
        if np.any(a_segment > 0):
            tags.append("post_activity")

    hour = pd.Timestamp(timestamp).hour
    if _is_overnight(hour, defs.circadian.overnight_start_hour, defs.circadian.overnight_end_hour):
        tags.append("overnight")

    missing_fraction: Optional[float] = None
    if "missing_flag" in window.columns and len(window) > 0:
        missing_fraction = float(window["missing_flag"].astype(float).mean())
    elif len(g) > 0:
        missing_fraction = float(np.mean(~np.isfinite(g)))
    if missing_fraction is not None and missing_fraction > defs.sensor_quality.max_missing_fraction:
        tags.append("missing_context")

    sq_col = defs.sensor_quality.warm_up_flag_column
    if sq_col in window.columns:
        col_vals = window[sq_col].astype(str).str.lower().tolist()
        warm_value = defs.sensor_quality.warm_up_value.lower()
        if any(warm_value in v for v in col_vals):
            tags.append("warm_up")

    return StateLabels(
        timestamp=pd.Timestamp(timestamp),
        patient_id=str(patient_id),
        tags=tags,
        slope_mg_dl_per_min=slope,
        rolling_sd_mg_dl=rolling_sd,
        missing_fraction=missing_fraction,
    )


def label_dataframe(
    df: pd.DataFrame,
    *,
    defs: StateDefinitions,
    lookback_minutes: int = 120,
    sampling_minutes: int = 5,
    stride_minutes: int = 5,
    patients: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Apply ``label_lookback_window`` along the time axis for every patient.

    Returns a long-format dataframe with one row per labeled prediction time.
    Windows that do not have enough samples for the lookback are skipped.
    """
    if df.empty:
        return pd.DataFrame()

    samples_per_window = max(2, int(lookback_minutes // max(sampling_minutes, 1)) + 1)
    stride_samples = max(1, int(stride_minutes // max(sampling_minutes, 1)))
    out_records: list[dict[str, object]] = []

    pids: Sequence[str]
    if patients is None:
        pids = sorted({str(x) for x in df["patient_id"].unique()})
    else:
        pids = [str(p) for p in patients]

    for pid in pids:
        sub = df.loc[df["patient_id"].astype(str) == pid].sort_values("timestamp").reset_index(drop=True)
        if len(sub) < samples_per_window:
            continue
        for end_idx in range(samples_per_window - 1, len(sub), stride_samples):
            start_idx = end_idx - samples_per_window + 1
            window = sub.iloc[start_idx : end_idx + 1]
            label = label_lookback_window(
                window,
                patient_id=pid,
                timestamp=window["timestamp"].iloc[-1],
                defs=defs,
                sampling_minutes=sampling_minutes,
            )
            out_records.append(label.to_record())
    return pd.DataFrame.from_records(out_records)
