"""Shared pytest fixtures and synthetic-trace helpers.

The synthetic traces here exist purely to exercise the code paths. They are
NOT representative of any real CGM cohort and are NOT used to claim any
empirical result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _trace_for_one_patient(
    patient_id: str,
    *,
    n_minutes: int = 240,
    sampling_minutes: int = 5,
    base_mg_dl: float = 130.0,
    drift_per_min: float = 0.0,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Build a clean synthetic CGM trace for one patient.

    The trace has constant + drift + small noise. Useful for slope tests.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n = int(n_minutes // sampling_minutes) + 1
    timestamps = pd.date_range("2026-01-01 00:00", periods=n, freq=f"{sampling_minutes}min")
    minutes = np.arange(n) * sampling_minutes
    values = base_mg_dl + drift_per_min * minutes + rng.normal(scale=0.5, size=n)
    return pd.DataFrame(
        {
            "patient_id": patient_id,
            "timestamp": timestamps,
            "glucose_value": values,
        }
    )


@pytest.fixture
def synthetic_stable_trace() -> pd.DataFrame:
    """A 4-hour, 5-min-cadence synthetic trace with no drift."""
    return _trace_for_one_patient("p_stable", n_minutes=240, drift_per_min=0.0)


@pytest.fixture
def synthetic_rising_trace() -> pd.DataFrame:
    """A trace with a strong rising slope (>= 2 mg/dL/min)."""
    return _trace_for_one_patient("p_rise", n_minutes=240, drift_per_min=2.5, base_mg_dl=80.0)


@pytest.fixture
def synthetic_falling_trace() -> pd.DataFrame:
    """A trace with a strong falling slope (<= -2 mg/dL/min)."""
    return _trace_for_one_patient("p_fall", n_minutes=240, drift_per_min=-2.5, base_mg_dl=200.0)


@pytest.fixture
def synthetic_two_patient_trace() -> pd.DataFrame:
    """Two patients, one stable and one rising, concatenated."""
    a = _trace_for_one_patient("p_stable", n_minutes=240, drift_per_min=0.0)
    b = _trace_for_one_patient("p_rise", n_minutes=240, drift_per_min=2.5, base_mg_dl=80.0)
    return pd.concat([a, b], ignore_index=True)


@pytest.fixture
def synthetic_with_missing() -> pd.DataFrame:
    """Trace with a deliberate 30-minute gap, used for missing-data handling."""
    rng = np.random.default_rng(1)
    base = _trace_for_one_patient("p_gap", n_minutes=240, rng=rng)
    base.loc[12:18, "glucose_value"] = np.nan
    return base
