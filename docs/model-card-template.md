# Model card template

Use this template to document any model evaluated with this repository.
Inspired by Mitchell et al., "Model Cards for Model Reporting", and the
TRIPOD+AI reporting guideline for clinical prediction models.

> ⚠️ This repository currently does **not** ship a trained model. This card is
> a template, not a description of any specific model.

---

## 1. Model identity

- **Model name / version.**
- **Model class.** (persistence, autoregressive, engineered-feature ML,
  sequence model, hybrid multitask, etc.)
- **Author(s) and date.**
- **Repository commit / artifact hash.**

## 2. Intended use

- **Intended task.** Short-horizon CGM forecasting and / or threshold-event
  risk estimation in T1D, for retrospective research evaluation.
- **Intended user.** Researchers and engineers studying calibrated, state-aware
  CGM risk estimation.
- **Out-of-scope uses.** Insulin dosing; carbohydrate prescription; replacement
  of manufacturer alarms or AID systems; patient-facing deployment without
  prospective and regulatory evaluation.

## 3. Inputs

- Channels consumed (subset of: `glucose_value`, `insulin_basal`,
  `insulin_bolus`, `carbs`, `meal_flag`, `activity`, `sleep_flag`,
  `sensor_quality`, `missing_flag`, temporal/circadian features).
- Lookback length and stride.
- Feature normalization / scaling.
- Handling of missing or imputed inputs.

## 4. Outputs

- Continuous forecast at horizons (e.g., 30, 60 min): scalar mg/dL.
- Risk probabilities per `(target, horizon)` for each configured threshold.
- Optional uncertainty intervals (note the method: conformal, ensemble,
  evidential, etc.).

## 5. Training data

- Source dataset(s) and version.
- Participant-level split strategy.
- Number of windows used for training / validation.
- Class prevalence per risk target.
- Data-quality filters applied.

## 6. Evaluation data

- External evaluation dataset(s) and version.
- Participant counts and CGM-day counts.
- Whether this set was locked during model development (yes / no).
- Recalibration policy on evaluation set (none / logistic / temperature /
  isotonic; subset size).

## 7. Metrics

Report **separately** for development and external evaluation, and **per
horizon and target**:

- Point forecast: RMSE, MAE, median absolute error.
- Discrimination: AUROC, AUPRC.
- Probabilistic: Brier score, Brier skill score.
- Calibration: reliability curve, ECE, calibration intercept, calibration slope.
- Alert usefulness: alerts/person-day, false-alert burden, missed-event rate,
  lead time, repeated-alert burden under cooldown.
- State-conditioned: all of the above sliced by state tag.
- Patient-level summary: median and IQR.
- Confidence intervals: participant-level bootstrap, n resamples reported.

Avoid claiming "improvement" without specifying which metric, which dataset,
and which comparison baseline.

## 8. Recalibration

- Method (logistic / temperature / isotonic / none).
- Whether intercept and slope are reported separately.
- Sample size used for recalibration.
- Whether the recalibrated result is reported as primary or sensitivity.

## 9. Failure modes and known limitations

- Calibration drift across patient subgroups.
- Performance in rare-event slices (e.g., < 54 mg/dL).
- Performance under sensor-quality degradation or large missing-data fractions.
- Sensitivity to insulin-on-board or carbs-on-board assumptions.
- Distribution shift between training and external cohorts.

## 10. Ethical considerations

- Could the model produce systematically worse predictions for any subgroup?
- Could the model encourage harmful behavior (over-correction, alert fatigue,
  false reassurance)?
- What protections are in place against use in unsupported populations
  (T2D, pregnancy, paediatrics, inpatient, fully closed-loop control)?

## 11. Reproducibility

- Random seed.
- Training time and hardware.
- Software versions (`pip freeze` / `pyproject.toml`).
- Run artifacts location.

## 12. Citation

How should the model be cited?
