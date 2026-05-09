"""Tests for state labeling.

The synthetic traces in conftest are deliberately simple so that a single
labeling decision is easy to reason about. They are NOT representative of any
real CGM cohort.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cgm_risk_eval.states.definitions import StateDefinitions
from cgm_risk_eval.states.labeling import label_lookback_window, label_dataframe
from cgm_risk_eval.states.transitions import detect_episodes


def test_stable_trace_is_tagged_stable(synthetic_stable_trace):
    defs = StateDefinitions()
    df = synthetic_stable_trace
    last_window = df.iloc[-25:]  # 24 samples * 5 min = 120 min lookback (last 25 rows)
    labels = label_lookback_window(
        last_window,
        patient_id="p_stable",
        timestamp=last_window["timestamp"].iloc[-1],
        defs=defs,
        sampling_minutes=5,
    )
    assert "stable" in labels.tags
    assert "rapid_rise" not in labels.tags
    assert "rapid_fall" not in labels.tags
    assert labels.slope_mg_dl_per_min is not None
    assert abs(labels.slope_mg_dl_per_min) < defs.slope.stable_max_abs_slope


def test_rising_trace_is_tagged_rapid_rise(synthetic_rising_trace):
    defs = StateDefinitions()
    df = synthetic_rising_trace
    last_window = df.iloc[-25:]
    labels = label_lookback_window(
        last_window,
        patient_id="p_rise",
        timestamp=last_window["timestamp"].iloc[-1],
        defs=defs,
        sampling_minutes=5,
    )
    assert "rapid_rise" in labels.tags
    assert "stable" not in labels.tags
    assert labels.slope_mg_dl_per_min is not None
    assert labels.slope_mg_dl_per_min >= defs.slope.rapid_rise_min_slope


def test_falling_trace_is_tagged_rapid_fall(synthetic_falling_trace):
    defs = StateDefinitions()
    df = synthetic_falling_trace
    last_window = df.iloc[-25:]
    labels = label_lookback_window(
        last_window,
        patient_id="p_fall",
        timestamp=last_window["timestamp"].iloc[-1],
        defs=defs,
        sampling_minutes=5,
    )
    assert "rapid_fall" in labels.tags
    assert "stable" not in labels.tags
    assert labels.slope_mg_dl_per_min is not None
    assert labels.slope_mg_dl_per_min <= defs.slope.rapid_fall_max_slope


def test_overnight_tag_is_time_based():
    defs = StateDefinitions()
    n = 25
    timestamps = pd.date_range("2026-01-01 02:00", periods=n, freq="5min")
    window = pd.DataFrame(
        {
            "patient_id": "p_overnight",
            "timestamp": timestamps,
            "glucose_value": np.full(n, 120.0),
        }
    )
    labels = label_lookback_window(
        window,
        patient_id="p_overnight",
        timestamp=timestamps[-1],
        defs=defs,
        sampling_minutes=5,
    )
    assert "overnight" in labels.tags


def test_high_variability_tag_triggers_on_swings():
    defs = StateDefinitions()
    n = 25
    timestamps = pd.date_range("2026-01-01 12:00", periods=n, freq="5min")
    rng = np.random.default_rng(42)
    swings = 130 + rng.normal(scale=60.0, size=n)
    window = pd.DataFrame(
        {
            "patient_id": "p_var",
            "timestamp": timestamps,
            "glucose_value": swings,
        }
    )
    labels = label_lookback_window(
        window,
        patient_id="p_var",
        timestamp=timestamps[-1],
        defs=defs,
        sampling_minutes=5,
    )
    assert "high_variability" in labels.tags
    assert labels.rolling_sd_mg_dl is not None
    assert labels.rolling_sd_mg_dl > defs.variability.high_threshold_sd_mg_dl


def test_missing_context_when_lookback_mostly_missing():
    defs = StateDefinitions()
    n = 25
    timestamps = pd.date_range("2026-01-01 12:00", periods=n, freq="5min")
    g = np.array([np.nan if i < 18 else 120.0 for i in range(n)])
    window = pd.DataFrame(
        {
            "patient_id": "p_miss",
            "timestamp": timestamps,
            "glucose_value": g,
            "missing_flag": (np.isnan(g)).astype(int),
        }
    )
    labels = label_lookback_window(
        window,
        patient_id="p_miss",
        timestamp=timestamps[-1],
        defs=defs,
        sampling_minutes=5,
    )
    assert "missing_context" in labels.tags
    assert labels.missing_fraction is not None
    assert labels.missing_fraction > defs.sensor_quality.max_missing_fraction


def test_label_dataframe_returns_one_row_per_window(synthetic_two_patient_trace):
    defs = StateDefinitions()
    out = label_dataframe(
        synthetic_two_patient_trace,
        defs=defs,
        lookback_minutes=120,
        sampling_minutes=5,
        stride_minutes=5,
    )
    assert not out.empty
    assert {"timestamp", "patient_id", "tags"}.issubset(out.columns)
    assert set(out["patient_id"].unique()) == {"p_stable", "p_rise"}
    nonempty = out["tags"].str.len() > 0
    assert nonempty.any()


def test_detect_episodes_on_clear_low_episode():
    rng = np.random.default_rng(0)
    n = 60
    timestamps = pd.date_range("2026-01-01 00:00", periods=n, freq="5min")
    g = 110 + rng.normal(scale=1.0, size=n)
    g[20:30] = 60.0  # 50 min below 70
    df = pd.DataFrame(
        {
            "patient_id": "p_low",
            "timestamp": timestamps,
            "glucose_value": g,
        }
    )
    episodes = detect_episodes(
        df,
        direction="below",
        threshold_mg_dl=70.0,
        consecutive_required=2,
        minimum_clear_minutes=15,
        sampling_minutes=5,
    )
    assert len(episodes) == 1
    ep = episodes[0]
    assert ep.onset == timestamps[20]
    assert ep.duration_minutes >= 45
