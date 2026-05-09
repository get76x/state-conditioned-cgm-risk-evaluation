"""Tests for the data contract: schema validation, preprocessing, splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cgm_risk_eval.data.preprocessing import (
    preprocess_patient,
    resample_patient,
    sort_and_dedupe,
    train_val_test_split,
    patient_grouped_kfold,
)
from cgm_risk_eval.data.validation import REQUIRED_COLUMNS, validate_schema


def test_validate_schema_flags_missing_required():
    df = pd.DataFrame({"timestamp": [], "glucose_value": []})
    rep = validate_schema(df)
    assert not rep.ok
    assert "patient_id" in rep.missing_required


def test_validate_schema_reports_capabilities_for_optional_columns():
    df = pd.DataFrame(
        {
            "patient_id": ["a"],
            "timestamp": pd.to_datetime(["2026-01-01"]),
            "glucose_value": [100.0],
            "insulin_basal": [0.5],
            "carbs": [30.0],
        }
    )
    rep = validate_schema(df)
    assert rep.ok
    assert rep.capabilities["insulin"] is True
    assert rep.capabilities["meal"] is True
    assert rep.capabilities.get("activity", False) is False


def test_validate_schema_warns_about_mmol_l_units():
    df = pd.DataFrame(
        {
            "patient_id": ["a"] * 5,
            "timestamp": pd.date_range("2026-01-01", periods=5, freq="5min"),
            "glucose_value": [5.5, 6.1, 7.0, 6.8, 5.9],
        }
    )
    rep = validate_schema(df)
    assert any("mmol/L" in n for n in rep.notes)


def test_required_columns_constant_is_stable():
    assert "patient_id" in REQUIRED_COLUMNS
    assert "timestamp" in REQUIRED_COLUMNS
    assert "glucose_value" in REQUIRED_COLUMNS


def test_sort_and_dedupe_drops_duplicate_timestamps():
    df = pd.DataFrame(
        {
            "patient_id": ["a", "a", "a"],
            "timestamp": pd.to_datetime(
                ["2026-01-01 00:00", "2026-01-01 00:00", "2026-01-01 00:05"]
            ),
            "glucose_value": [100.0, 999.0, 110.0],
        }
    )
    out = sort_and_dedupe(df)
    assert len(out) == 2
    assert out["glucose_value"].iloc[0] == 100.0


def test_resample_patient_fills_short_gaps_and_flags_missing():
    n = 10
    timestamps = pd.date_range("2026-01-01 00:00", periods=n, freq="5min")
    df = pd.DataFrame(
        {
            "patient_id": "a",
            "timestamp": timestamps,
            "glucose_value": [100.0, 105.0, np.nan, np.nan, 120.0, 125.0, 130.0, 135.0, 140.0, 145.0],
        }
    )
    out = resample_patient(df, sampling_minutes=5, max_gap_minutes_for_interpolation=15)
    assert "missing_flag" in out.columns
    assert out["missing_flag"].sum() >= 2
    assert out["glucose_value"].notna().sum() >= 8  # filled by interpolation


def test_resample_patient_rejects_multiple_patients():
    df = pd.DataFrame(
        {
            "patient_id": ["a", "b"],
            "timestamp": pd.to_datetime(["2026-01-01", "2026-01-01"]),
            "glucose_value": [100.0, 110.0],
        }
    )
    with pytest.raises(ValueError):
        resample_patient(df)


def test_preprocess_patient_handles_two_patients(synthetic_two_patient_trace):
    out = preprocess_patient(synthetic_two_patient_trace)
    assert set(out["patient_id"].unique()) == {"p_stable", "p_rise"}
    assert "missing_flag" in out.columns


def test_train_val_test_split_partitions_patients():
    pids = [f"p{i}" for i in range(20)]
    splits = train_val_test_split(pids, test_fraction=0.2, validation_fraction=0.2, seed=0)
    all_assigned = set(splits.train) | set(splits.validation) | set(splits.test)
    assert all_assigned == set(pids)
    assert len(set(splits.train) & set(splits.test)) == 0
    assert len(set(splits.train) & set(splits.validation)) == 0


def test_train_val_test_split_rejects_random_window():
    with pytest.raises(NotImplementedError):
        train_val_test_split(["a", "b"], strategy="random_window")


def test_patient_grouped_kfold_covers_all_patients_exactly_once_in_validation():
    pids = [f"p{i}" for i in range(15)]
    folds = patient_grouped_kfold(pids, n_folds=5, seed=0)
    assert len(folds) == 5
    seen_in_val: set[str] = set()
    for f in folds:
        assert len(set(f.train) & set(f.validation)) == 0
        seen_in_val.update(f.validation)
    assert seen_in_val == set(pids)
