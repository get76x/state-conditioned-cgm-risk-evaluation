# Evaluation protocol

This document describes how a future experiment using this repository should be conducted.
It mirrors the proposed protocol in the source write-up. The protocol is designed so that
each step is **prespecified**: hyperparameters, thresholds, splits, recalibration policies,
and operating points are decided before looking at the external evaluation set.

## 1. Endpoints

- **Primary endpoint.** External-validation Brier score for incident glucose < 70 mg/dL
  within 30 minutes in alert-eligible windows. The proposed external dataset is
  [DiaTrend](https://doi.org/10.1038/s41597-023-02469-5).
- **Primary comparison.** The hybrid state-aware model versus the best CGM-only baseline
  (selected on development data only).
- **Secondary endpoints.** RMSE/MAE per horizon, AUROC, AUPRC, calibration slope/intercept,
  alert precision, missed-event rate, alarms per person-day, lead time, recalibration gain,
  and OpenAPS distribution-shift stress test.

## 2. Datasets and roles (proposed)

| Dataset    | Role                          | Splitting                                  |
|------------|-------------------------------|--------------------------------------------|
| OhioT1DM   | Development and ablation      | Participant-level grouped cross-validation |
| DiaTrend   | Primary external validation   | Locked; analyzed only after dev is frozen  |
| OpenAPS    | Distribution-shift stress test | Frozen release; T1D-self-reported only    |

Each dataset has its own access procedure. **This repository does not redistribute any
patient data.**

## 3. Inclusion and exclusion logic

A candidate prediction timestamp is included if:

- the lookback window has at least `min_lookback_coverage` (default 0.8) of expected
  samples,
- the future window of length `max(horizons_minutes)` has at least `min_horizon_coverage`
  (default 0.8) of expected samples,
- the sensor is not in warm-up at any time during the lookback,
- session metadata does not indicate a sensor-session failure.

For incident hypoglycemia targets (`low_70`, `low_54`), windows are **alert-eligible only
if the patient is not already below the threshold at prediction time**. This rule is
toggled per target via the `require_incident` flag in `configs/evaluation.yaml`.

Exact missingness thresholds are surfaced in config and tested in sensitivity analyses.

## 4. Episode and alert definitions

- A **low-glucose episode** is at least two consecutive 5-minute CGM values below the
  threshold after at least 15 minutes above that threshold. The first below-threshold value
  is the episode onset; the second confirms the episode.
- A **high-glucose episode** is defined analogously for 180 mg/dL or 250 mg/dL.
- An **alert is timely** if it occurs within a prespecified lead-time window before episode
  onset and before the event has begun.
- Repeated alerts within an episode are not counted as independent successes.
- A **cooldown period** (default 30 min, configurable) is enforced after an alert. False
  alerts are reported per person-day and per alert-eligible hour, not just as
  false-positive windows.

## 5. Splits and validation

- OhioT1DM development uses **participant-level grouped cross-validation**. No
  random-window split is acceptable for the main analysis.
- Hyperparameter selection, early stopping, feature selection, and threshold selection
  occur **inside development** without access to DiaTrend labels.
- DiaTrend is **locked** until external validation. The external analysis reports the
  primary endpoint, primary comparison, and prespecified secondary metrics.
- OpenAPS is analyzed **only after** the DiaTrend external-validation analysis is
  complete.

## 6. Calibration strategy

Calibration is analyzed in four layers:

1. **Apparent calibration.** On OhioT1DM validation folds.
2. **Held-out calibration.** Post-hoc calibration using held-out development data only.
3. **External calibration.** On DiaTrend without updating.
4. **External recalibration sensitivity.** Logistic recalibration (intercept + slope) on a
   small DiaTrend calibration subset, reported separately from the locked external
   result.

Logistic recalibration is primary. Temperature scaling and isotonic regression are
sensitivity analyses (isotonic used cautiously in rare-event slices).

## 7. Statistical uncertainty

- **Participant-level bootstrap** intervals are the primary uncertainty estimates.
- **Episode-level bootstrap** intervals are reported for alert outcomes where feasible.
- **Window-level confidence intervals** that treat every 5-minute sample as independent
  are **not** used for primary inference.

For DiaTrend, long histories increase the number of windows but not the number of
independent participants. Estimates report participant-level variability and, where
appropriate, the median and IQR of participant-specific outcomes.

## 8. Subgroup and context-stratified evaluation

The model is evaluated in clinically important slices:

- overnight and early-morning windows,
- postprandial windows,
- post-exercise / activity-recovery windows,
- high glycemic variability windows,
- rebound periods after hypoglycemia,
- sensor-quality-degraded or missingness-heavy segments,
- low and high baseline-hypoglycemia-prevalence participants.

Subgroup conclusions are **descriptive** unless sample size supports formal inference. The
protocol avoids strong fairness or subgroup-superiority claims from small or
demographically imbalanced cohorts.

## 9. Decision-utility analysis (secondary)

A decision-curve / net-benefit-style analysis quantifies the tradeoff between missed
hypoglycemia and false alerts across risk thresholds. For a patient-facing alert system,
this is more honest than reporting only AUROC or RMSE because users experience discrete
alerts and missed events rather than curves.

## 10. Reporting expectations

Each run writes:

- a copy of the active configs (`baseline.yaml`, `evaluation.yaml`,
  `state_definitions.yaml`),
- per-target / per-horizon metric tables,
- state-conditioned metric tables,
- reliability-curve data and plots,
- alert-simulation summaries,
- a short markdown report (`reports/<run_id>/REPORT.md`).

If no dataset is provided, `scripts/generate_report.py` produces a **protocol-only**
report stating that no experiments were run.
