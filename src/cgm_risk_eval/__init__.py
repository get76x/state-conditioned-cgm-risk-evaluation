"""cgm_risk_eval — research framework for state-conditioned CGM risk evaluation.

This package implements the protocol described in:

    R. Chouhan, "A Proposed Protocol for State-Aware, Calibration-First CGM
    Risk Prediction in Type 1 Diabetes." May 2026.

The package is intentionally modest in scope. It provides:

* a documented data contract and validator,
* configurable state labeling,
* simple, transparent baseline models,
* calibration utilities (reliability curve, Brier, ECE, conformal scaffold),
* point-forecast and risk metrics, including state-conditioned variants,
* an evaluation runner that emits markdown reports.

It does not provide a deployed model and is not a clinical decision system.
See ``docs/safety-and-limitations.md`` for safety framing.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
