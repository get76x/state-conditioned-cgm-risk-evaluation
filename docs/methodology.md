# Methodology

This document describes the methodology that the code in `src/cgm_risk_eval/` implements.
It mirrors the formal problem formulation in the source write-up and the
[evaluation protocol](evaluation-protocol.md).

## 1. Input representation

For each patient, the data is a long-format multichannel time series. At time `t`, the
observed input is:

```
x_t = [g_t, i_t, m_t, a_t, c_t, q_t]
```

where:

- `g_t` — CGM glucose value (mg/dL),
- `i_t` — insulin-related variables (basal rate, bolus, optional insulin-on-board proxy),
- `m_t` — meal / carbohydrate variables (carbs in grams, optional meal flag),
- `a_t` — activity / physiology variables (activity intensity, heart rate, etc.),
- `c_t` — temporal / circadian variables (time of day, day of week),
- `q_t` — sensor-quality and missingness flags.

Optional channels (`i_t`, `m_t`, `a_t`, `q_t`) are not assumed to exist in every dataset.
The validator in `cgm_risk_eval.data.validation` reports which channels are present so
downstream code can degrade gracefully.

## 2. Lookback windows and horizons

For a lookback length `L` (in minutes) ending at time `t`, the input window is:

```
X_{t-L:t} = { x_{t-L}, ..., x_t }
```

The protocol uses two horizons by default:

```
h ∈ {30, 60} minutes
```

A continuous forecast model produces:

```
ĝ_{t+h} = f_θ( X_{t-L:t} )
```

A risk model produces threshold-event probabilities (see §4 and §5).

`configs/baseline.yaml` sets the default lookback (120 minutes), stride (5 minutes), and
horizons. The window builder in `cgm_risk_eval.features.windows` enforces minimum
coverage thresholds for both the lookback and the future horizon. Windows that fail those
coverage checks, or that fall inside sensor warm-up, are excluded.

## 3. State labeling

Each prediction window is annotated with one or more **state tags** computed from its
lookback. Tags are deliberately non-exclusive — a single window can be tagged
`rising` + `post_meal` + `high_variability` + `overnight`, etc.

Default tags (configurable in `configs/state_definitions.yaml`):

- **stable** — `|slope|` over the last 15 min ≤ 1 mg/dL/min,
- **rising** — slope > 1 and < 2 mg/dL/min,
- **falling** — slope > -2 and < -1 mg/dL/min,
- **rapid_rise** — slope ≥ 2 mg/dL/min,
- **rapid_fall** — slope ≤ -2 mg/dL/min,
- **hypo_recent** — any value < 70 mg/dL in the last 60 min,
- **hyper_recent** — any value > 180 mg/dL in the last 60 min,
- **post_hypo_recovery** — within 60 min of the resolution of a hypo episode,
- **high_variability** — rolling SD of glucose over the last 60 min > 30 mg/dL,
- **post_meal** — a logged carb event ≥ 10 g in the last 180 min (omitted if no carbs),
- **post_activity** — a logged activity event in the last 240 min (omitted if no activity),
- **overnight** — local time between 23:00 and 07:00,
- **missing_context** — the lookback window has > 20% missing or imputed values,
- **warm_up** — sensor warm-up flag observed in the lookback.

These thresholds are starting points, not clinical truth. They depend on protocol and
dataset and should be revisited for any new study.

## 4. Risk-target construction

Define `T_{t,h} = { τ : t < τ ≤ t + h }`. For each configured threshold, the future-window
risk label is:

```
y^{low70}_{t,h}  = 1{ min_{τ in T_{t,h}} g_τ < 70  }
y^{low54}_{t,h}  = 1{ min_{τ in T_{t,h}} g_τ < 54  }
y^{high180}_{t,h} = 1{ max_{τ in T_{t,h}} g_τ > 180 }
y^{high250}_{t,h} = 1{ max_{τ in T_{t,h}} g_τ > 250 }
```

Two additional optional targets are supported:

- **rapid_decline** — minimum slope over `T_{t,h}` ≤ a configurable cutoff,
- **high_variability** — SD of glucose over `T_{t,h}` exceeds a configurable cutoff.

For "incident" hypoglycemia targets, the window is **alert-eligible** only if the patient is
not already below the threshold at prediction time `t`. This avoids rewarding a model for
predicting an event that has already begun.

## 5. Models

The proposed protocol compares four model strata. Strata 1 and 3 are implemented in this
repository as runnable baselines. Strata 4 and 5 are exposed as a `ModelInterface` so they
can be added later without changing the evaluation runner.

| Stratum                  | Implemented here?  | Notes                                          |
|--------------------------|--------------------|------------------------------------------------|
| Persistence              | Yes                | Predicts `g_t` for all future horizons         |
| Autoregressive / ARX     | Yes (linear)       | Linear regression on lookback window           |
| Engineered-state ML      | Yes (linear / RF)  | Uses explicit state features                   |
| Sequence model           | Interface only     | LSTM / TCN / Transformer can be added          |
| Hybrid multitask         | Interface only     | Shared encoder + regression and event heads    |

The model interface (`cgm_risk_eval.models.interfaces.ModelInterface`) prescribes:

- `fit(X, y_continuous, y_events, **kwargs)` — fit with optional multitask labels,
- `predict_glucose(X, horizons)` — return `ĝ_{t+h}` for each requested horizon,
- `predict_risk(X, horizons, targets)` — return calibrated probabilities per
  `(target, horizon)`.

## 6. Calibration

Calibration is treated in layers, mirroring the source write-up:

1. **Apparent calibration.** Calibration on development validation folds.
2. **Held-out calibration.** Post-hoc calibration using held-out development data only.
3. **External calibration.** Performance on a locked external set without updating.
4. **External recalibration sensitivity.** Logistic recalibration with intercept and slope
   using a small external calibration subset, reported separately from the locked external
   result.

Logistic recalibration is the primary recalibration method (interpretable; corrects
baseline-risk shift and probability scaling). Temperature scaling and isotonic regression
are sensitivity analyses; isotonic regression is used cautiously because it overfits in
rare-event or small-calibration settings.

The conformal-prediction module (`cgm_risk_eval.calibration.conformal`) is currently a
**scaffold only** — it defines the interface (split conformal for regression intervals;
Mondrian / class-conditional conformal for binary risk) but does not claim a validated
implementation.

## 7. Evaluation

The evaluation runner (`cgm_risk_eval.evaluation.runner`) computes:

- **Point-forecast.** RMSE, MAE, median absolute error per horizon.
- **Risk discrimination.** AUROC, AUPRC per `(target, horizon)`.
- **Probabilistic.** Brier score, Brier skill score relative to a prevalence-only model.
- **Calibration.** Reliability curves, ECE, calibration intercept, calibration slope.
- **State-conditioned.** All of the above sliced by state tag.
- **Patient-level.** Aggregated as median and IQR of patient-specific metrics.
- **Alert simulation.** Episode-level alerts/person-day, false-alert rate, missed-event
  rate, lead time under a cooldown policy.

Splits use **patient-level grouped cross-validation** by default. Random-window splits are
not used for primary inference because adjacent CGM windows are highly autocorrelated.

Confidence intervals use **participant-level bootstrap** by default. Window-level
confidence intervals that treat every 5-minute sample as independent are not used for
primary inference.

## 8. Reproducibility

- A single `seed` is read from the active config and threaded through `numpy`, `random`,
  and any sklearn estimators.
- All run artifacts (split indices, model parameters where small enough, metric tables,
  reliability-curve data, plots) are written to `reports/<run_name>/`.
- The exact configs used for a run are copied alongside the artifacts.
