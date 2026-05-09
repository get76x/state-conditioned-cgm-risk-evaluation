"""Tests for point-forecast and risk metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cgm_risk_eval.metrics.point_forecast import mae, median_absolute_error, rmse
from cgm_risk_eval.metrics.risk_metrics import (
    auprc,
    auroc,
    threshold_event_label,
)
from cgm_risk_eval.metrics.state_conditioned import group_metric_by_state


def test_rmse_perfect_predictions():
    y = np.array([100.0, 110.0, 120.0, 130.0])
    assert rmse(y, y) == 0.0


def test_rmse_mae_match_known_values():
    y = np.array([100.0, 110.0, 120.0])
    yhat = np.array([90.0, 110.0, 140.0])
    expected_rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    expected_mae = float(np.mean(np.abs(y - yhat)))
    assert abs(rmse(y, yhat) - expected_rmse) < 1e-12
    assert abs(mae(y, yhat) - expected_mae) < 1e-12


def test_rmse_ignores_nans():
    y = np.array([100.0, np.nan, 120.0])
    yhat = np.array([110.0, 200.0, 130.0])
    expected = float(np.sqrt(np.mean(np.array([100.0, 100.0]))))
    assert abs(rmse(y, yhat) - expected) < 1e-12


def test_median_absolute_error_robust_to_one_outlier():
    y = np.array([100.0, 110.0, 120.0, 130.0])
    yhat = np.array([100.0, 110.0, 120.0, 1000.0])
    assert median_absolute_error(y, yhat) == 0.0


def test_threshold_event_label_below():
    seg_below = np.array([72.0, 71.0, 65.0, 80.0])
    assert threshold_event_label(seg_below, direction="below", threshold_mg_dl=70.0) == 1
    seg_safe = np.array([90.0, 95.0, 110.0])
    assert threshold_event_label(seg_safe, direction="below", threshold_mg_dl=70.0) == 0


def test_threshold_event_label_undefined_for_all_nan():
    seg = np.array([np.nan, np.nan])
    assert threshold_event_label(seg, direction="below", threshold_mg_dl=70.0) == -1


def test_auroc_with_ranked_scores_equals_one():
    y = np.array([0, 0, 0, 1, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert auroc(y, score) == 1.0
    assert auprc(y, score) == 1.0


def test_auroc_returns_nan_for_one_class():
    y = np.array([0, 0, 0])
    score = np.array([0.1, 0.5, 0.9])
    assert np.isnan(auroc(y, score))
    assert np.isnan(auprc(y, score))


def test_group_metric_by_state_overall_matches_unstratified():
    y = np.array([100.0, 110.0, 120.0, 130.0])
    yhat = np.array([100.0, 110.0, 130.0, 130.0])
    state_tags = ["stable", "stable,rising", "rising", "stable"]
    df = group_metric_by_state(
        rmse,
        y_true=y,
        y_pred_or_prob=yhat,
        state_tags=state_tags,
        tags_to_report=["stable", "rising"],
        min_count=1,
        metric_name="rmse",
    )
    overall = df.loc[df["state"] == "overall", "rmse"].iloc[0]
    assert isinstance(df, pd.DataFrame)
    assert abs(overall - rmse(y, yhat)) < 1e-12
    stable = df.loc[df["state"] == "stable", "count"].iloc[0]
    assert stable == 3


def test_group_metric_by_state_below_min_count_yields_nan():
    y = np.array([100.0, 110.0])
    yhat = np.array([95.0, 115.0])
    df = group_metric_by_state(
        rmse,
        y_true=y,
        y_pred_or_prob=yhat,
        state_tags=["stable", "stable"],
        tags_to_report=["stable", "high_variability"],
        min_count=10,
        metric_name="rmse",
    )
    stable_row = df.loc[df["state"] == "stable"].iloc[0]
    assert stable_row["count"] == 2
    assert np.isnan(stable_row["rmse"])
    hv_row = df.loc[df["state"] == "high_variability"].iloc[0]
    assert hv_row["count"] == 0
