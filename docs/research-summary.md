# Research summary

This document summarizes the research write-up that this repository operationalizes:
*A Proposed Protocol for State-Aware, Calibration-First CGM Risk Prediction in Type 1
Diabetes* (R. Chouhan, May 2026). The write-up is **a methodological protocol, not a
completed modeling study.** No experiments were run for it. The goal of this repository is
to make that protocol legible and reproducible as code.

## Thesis

CGM prediction in type 1 diabetes (T1D) should be evaluated primarily as **calibrated,
state-conditioned risk estimation under explicit alert-burden constraints** — not as
short-horizon point forecasting alone.

The same CGM value can imply very different near-term risk depending on recent insulin
exposure, meal timing, activity, sleep, glucose trend, glycemic variability, and sensor
reliability. A model that lowers RMSE but produces miscalibrated probabilities, excessive
false alarms, or weak external performance may not improve self-management.

## Why this framing

The clinical-prediction-model literature is explicit that **discrimination, calibration,
overall performance, and clinical usefulness are distinct domains** and that no single
summary statistic is sufficient
([TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378);
[Huang et al. 2020](https://doi.org/10.1093/jamia/ocz228)).
The CGM prediction literature is broad — Lubasinski et al. (2024) reviewed 138 T1D
blood-glucose prediction models in nutrition analytics alone — but those strands are
typically evaluated separately:

- forecast-centric papers emphasize MAE / RMSE,
- event-prediction papers emphasize discrimination and lead time,
- multimodal papers emphasize raw error reduction,
- probabilistic papers emphasize intervals or uncertainty,
- clinical-prediction-methodology papers emphasize calibration and external validity.

The remaining gap is a **unified T1D-specific protocol** that compares explicit, implicit,
and hybrid patient-state representations using calibrated threshold risk, external
validation, and alert burden as first-class outcomes.

## Patient state

This protocol distinguishes:

- **raw data** — observed time-stamped signals and logs (glucose, insulin, carbs, activity,
  device metadata, missingness patterns);
- **context** — the clinically meaningful situation those observations imply (overnight vs
  daytime, postprandial vs fasting, post-exercise vs sedentary, recent hypoglycemia vs
  stable euglycemia, reliable vs degraded sensor segment);
- **patient state** — the compact representation passed to the model, summarizing glycemic,
  therapeutic, behavioral, temporal, and observation-quality conditions.

Three state concepts are compared:

| Concept       | Source                                     | Audit / debugging                |
|---------------|--------------------------------------------|----------------------------------|
| Explicit      | Engineered interpretable summaries         | Easy; values are inspectable     |
| Implicit      | Sequence encoder over multichannel history | Hard; latent vector              |
| Hybrid        | Concatenation of explicit + learned state  | Mixed; each branch is auditable  |

The hybrid state is the proposed main model, but it must be tested against simpler models. A
hybrid model that improves internal RMSE but fails external calibration would not support
the central thesis.

## Outcomes and primary endpoint (as proposed in the write-up)

- **Primary endpoint.** DiaTrend external-validation Brier score for incident glucose below
  70 mg/dL within 30 minutes in alert-eligible windows.
- **Primary comparison.** Hybrid state-aware model versus the best CGM-only baseline.

All other analyses — 60-minute hypoglycemia prediction, < 54 mg/dL prediction, > 180 and
> 250 mg/dL prediction, continuous forecasting, AUROC, AUPRC, calibration slope/intercept,
alert precision, missed-event rate, alarms per person-day, lead time, context robustness,
recalibration gain, and OpenAPS stress testing — are secondary.

## Dataset strategy (as proposed)

| Dataset    | Role in proposed protocol      | Strength                                         | Limitation                                             |
|------------|--------------------------------|--------------------------------------------------|--------------------------------------------------------|
| OhioT1DM   | Development and ablation       | Rich multimodal annotation                       | Only 12 participants                                   |
| DiaTrend   | Primary external validation    | 54 participants, ~27.5k CGM days                 | Less detailed lifestyle annotation                     |
| OpenAPS    | Robustness / distribution-shift | Large free-living AID data with insulin context | Self-selection; AID-specific behavior; governance      |

The portable-state feature set is used for primary external validation because OhioT1DM-only
annotations cannot be fairly transported to DiaTrend. Rich-state analyses remain available
for ablation and mechanism exploration.

## What this repository is

- A **research framework and code scaffold** that mirrors the protocol.
- Configurable state-labeling, baselines, calibration metrics, and stratified reporting.
- Tests for the parts of the pipeline that should not silently break.

## What this repository is not

- It is **not** an empirical evaluation. No model was trained, no dataset was reanalyzed,
  no prospective clinical outcomes were observed.
- It is **not** a clinical decision system, a deployed model, a diagnostic tool, or a
  treatment recommendation tool.
- It is **not** intended to replace manufacturer CGM alarms, automated-insulin-delivery
  algorithms, or clinician judgment.

## Selected references

The full reference list is in the source write-up. A few that directly motivate the
methodological choices in this repository:

- Battelino T. et al. *Clinical Targets for CGM Data Interpretation: Recommendations from
  the International Consensus on Time in Range.* Diabetes Care, 42(8), 2019.
- Collins G. S. et al. *TRIPOD+AI statement.* BMJ, 385:e078378, 2024.
- Huang Y. et al. *A tutorial on calibration measurements and calibration models for
  clinical prediction models.* JAMIA, 27(4):621–633, 2020.
- Marling C., Bunescu R. *The OhioT1DM Dataset for Blood Glucose Level Prediction: Update
  2020.* CEUR Workshop Proceedings, 2020.
- Prioleau T. et al. *DiaTrend.* Scientific Data, 10:556, 2023.
- Lubasinski N. et al. *Blood Glucose Prediction from Nutrition Analytics in Type 1
  Diabetes: A Review.* Nutrients, 16(14):2214, 2024.
