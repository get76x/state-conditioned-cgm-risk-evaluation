"""Calibration utilities: reliability curves, conformal scaffold, intervals."""

from cgm_risk_eval.calibration.reliability import (
    ReliabilityCurve,
    reliability_curve,
)
from cgm_risk_eval.calibration.conformal import (
    SplitConformalRegressor,
)
from cgm_risk_eval.calibration.uncertainty import (
    UncertaintyInterval,
    naive_residual_interval,
)

__all__ = [
    "ReliabilityCurve",
    "reliability_curve",
    "SplitConformalRegressor",
    "UncertaintyInterval",
    "naive_residual_interval",
]
