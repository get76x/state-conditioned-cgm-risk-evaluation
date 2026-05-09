"""Tests for calibration metrics and the conformal scaffold."""

from __future__ import annotations

import numpy as np

from cgm_risk_eval.calibration.conformal import SplitConformalRegressor
from cgm_risk_eval.calibration.reliability import reliability_curve
from cgm_risk_eval.metrics.calibration_metrics import (
    brier_score,
    brier_skill_score,
    calibration_intercept_slope,
    expected_calibration_error,
)


def test_brier_score_perfect_when_probs_match_outcomes():
    y = np.array([0, 1, 1, 0, 1])
    p = y.astype(float)
    assert brier_score(y, p) == 0.0


def test_brier_score_known_value():
    y = np.array([1.0, 0.0])
    p = np.array([0.8, 0.3])
    expected = float(np.mean(np.array([(0.8 - 1.0) ** 2, (0.3 - 0.0) ** 2])))
    assert abs(brier_score(y, p) - expected) < 1e-12


def test_brier_skill_score_zero_for_prevalence_baseline():
    rng = np.random.default_rng(0)
    n = 5000
    y = rng.binomial(1, 0.2, size=n)
    # Use the empirical prevalence as the constant probability so the model
    # exactly matches the BSS reference baseline.
    p = np.full(n, float(np.mean(y)), dtype=float)
    bss = brier_skill_score(y, p)
    assert abs(bss) < 1e-9


def test_ece_zero_for_perfectly_calibrated_constant():
    rng = np.random.default_rng(1)
    n = 20000
    y = rng.binomial(1, 0.3, size=n)
    p = np.full(n, 0.3, dtype=float)
    val = expected_calibration_error(y, p, n_bins=10, strategy="uniform")
    assert val < 0.01


def test_ece_increases_for_systematic_overconfidence():
    rng = np.random.default_rng(2)
    n = 5000
    y = rng.binomial(1, 0.2, size=n)
    overconfident = np.full(n, 0.8, dtype=float)
    val = expected_calibration_error(y, overconfident, n_bins=10)
    assert val > 0.5


def test_reliability_curve_uniform_bins_have_correct_edges():
    p = np.linspace(0.05, 0.95, 100)
    y = (p > 0.5).astype(int)
    rc = reliability_curve(p, y, n_bins=10, strategy="uniform")
    assert rc.bin_edges[0] == 0.0
    assert rc.bin_edges[-1] == 1.0
    assert rc.n_bins == 10
    assert rc.bin_counts.sum() == 100


def test_calibration_intercept_slope_recovers_unit_slope_for_calibrated_model():
    rng = np.random.default_rng(3)
    n = 4000
    z = rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-z))
    y = rng.binomial(1, p)
    fit = calibration_intercept_slope(y, p)
    assert abs(fit.slope - 1.0) < 0.15
    assert abs(fit.intercept) < 0.2


def test_split_conformal_yields_target_coverage():
    rng = np.random.default_rng(4)
    n = 2000
    y = rng.normal(size=n)
    yhat = y + rng.normal(scale=0.5, size=n)
    calib_idx = np.arange(0, n // 2)
    test_idx = np.arange(n // 2, n)
    scr = SplitConformalRegressor(alpha=0.1)
    scr.calibrate(y[calib_idx], yhat[calib_idx])
    lo, hi = scr.predict_interval(yhat[test_idx])
    coverage = float(np.mean((y[test_idx] >= lo) & (y[test_idx] <= hi)))
    assert coverage > 0.85
