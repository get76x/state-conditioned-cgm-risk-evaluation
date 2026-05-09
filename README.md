# state-conditioned-cgm-risk-evaluation

A research framework and evaluation protocol for **state-conditioned, calibration-first risk
prediction** in continuous glucose monitoring (CGM) for type 1 diabetes (T1D).

> This repository explores CGM prediction as a calibrated, state-conditioned risk estimation
> problem rather than only a point forecasting task.

---

## One-sentence summary

CGM prediction systems should be evaluated not only by average point forecast error, but also
by their ability to provide **calibrated, state-aware risk estimates** that support safer
decision-making.

## Status

This repository currently contains the **research framework, evaluation protocol, and
reproducible code scaffold** described in the accompanying write-up
(*A Proposed Protocol for State-Aware, Calibration-First CGM Risk Prediction in Type 1
Diabetes*, R. Chouhan, May 2026).

**No experiments have been run.** No model has been trained, no dataset has been reanalyzed,
and no prospective clinical outcomes have been observed in this repository. It does not claim
prospective clinical validation. All performance numbers cited in the write-up refer to prior
literature.

## Problem statement

Type 1 diabetes is a lifelong insulin-dependent condition whose daily management requires
repeated decisions about insulin, food, activity, sleep, and responses to rapidly changing
glucose values. CGM has become central to that management, but most published CGM prediction
work is evaluated as short-horizon **point forecasting** — minimizing MAE or RMSE on 30- to
60-minute glucose forecasts.

Point accuracy is necessary but not sufficient for clinical decision support. A model that
lowers RMSE but produces miscalibrated probabilities, excessive false alarms, or weak external
performance may not improve self-management. The clinical prediction-model literature is
explicit that discrimination, calibration, overall performance, and clinical usefulness are
distinct domains and that no single summary statistic is sufficient
([TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378);
[Huang et al. 2020](https://doi.org/10.1093/jamia/ocz228)).

## Research motivation

The same CGM value can imply very different near-term risk depending on:

- recent insulin exposure (insulin-on-board),
- meal timing (postprandial vs fasting),
- recent activity (post-exercise glucose decline),
- glucose trend and acceleration,
- short-term variability,
- circadian state (overnight vs daytime),
- recent hypoglycemia recovery,
- and **sensor data quality** (warm-up, dropout, compression artifact, missingness).

A glucose value of 110 mg/dL has a different short-horizon risk profile when the patient is
fasting overnight versus when they recently exercised, are rapidly declining, or have
substantial active insulin. Treating these conditions as a *patient state* — and conditioning
risk estimates on that state — is the core abstraction in this work.

## Core contribution

This repository provides:

1. A **conceptual framing** of CGM prediction as state-conditioned risk estimation under
   alert-burden constraints.
2. A **modular code scaffold** for data validation, state labeling, baseline modeling,
   calibration analysis, and stratified evaluation.
3. A **prespecified evaluation protocol** that treats calibration, alert burden, and external
   validity as first-class outcomes rather than afterthoughts.
4. **Placeholder-safe interfaces** so that dataset-specific loaders (OhioT1DM, DiaTrend,
   OpenAPS) can be added without changing the rest of the pipeline.
5. **Tests** for the parts of the pipeline that should not silently break — state labeling,
   risk-target construction, and the calibration / point-forecast metrics.

## Why state-conditioned evaluation matters

A model that is accurate *on average* can still be clinically problematic if its errors
cluster in high-stakes states such as overnight, post-exercise, recent hypoglycemia recovery,
or sensor-quality-degraded periods. Average metrics hide that. State-conditioned evaluation
exposes it. Specifically, this repository supports stratified reporting across:

- overnight and early-morning windows,
- postprandial windows,
- post-exercise / activity-recovery windows,
- high glycemic variability windows,
- rebound periods after hypoglycemia,
- sensor-quality-degraded or missingness-heavy segments.

Subgroup conclusions are treated as **descriptive** unless sample size supports formal
inference.

## Repository structure

```
state-conditioned-cgm-risk-evaluation/
├── README.md
├── LICENSE
├── pyproject.toml
├── .env.example
├── .gitignore
├── configs/
│   ├── baseline.yaml             # Lookback / horizon / split config
│   ├── evaluation.yaml           # Metrics, thresholds, stratification config
│   └── state_definitions.yaml    # State-labeling thresholds and rules
├── docs/
│   ├── research-summary.md
│   ├── methodology.md
│   ├── evaluation-protocol.md
│   ├── safety-and-limitations.md
│   ├── data-card-template.md
│   └── model-card-template.md
├── src/cgm_risk_eval/
│   ├── data/                     # Loaders, preprocessing, schema validation
│   ├── states/                   # State definitions, labeling, transitions
│   ├── features/                 # Lookback windows, derived features
│   ├── models/                   # Baselines and the model interface
│   ├── calibration/              # Reliability curves, conformal scaffold
│   ├── metrics/                  # Point-forecast, risk, calibration, state-conditioned
│   ├── evaluation/               # Runner, stratified eval, reporting
│   ├── visualization/            # Plot helpers
│   └── utils/                    # Config loader, logging
├── notebooks/                    # Optional walkthroughs
├── scripts/                      # CLI entrypoints
├── tests/                        # pytest suite
└── reports/                      # Generated markdown reports land here
```

## Data contract

The pipeline expects a long-format CGM table per patient. Required and optional fields are
documented in [`docs/data-card-template.md`](docs/data-card-template.md) and validated by
`cgm_risk_eval.data.validation`.

| Field            | Required | Description                                                |
|------------------|----------|------------------------------------------------------------|
| `patient_id`     | yes      | Stable per-patient identifier                              |
| `timestamp`      | yes      | Timezone-aware datetime, monotonic per patient             |
| `glucose_value`  | yes      | mg/dL CGM reading                                          |
| `insulin_basal`  | optional | Basal insulin rate or delivered units in interval          |
| `insulin_bolus`  | optional | Bolus insulin units                                        |
| `carbs`          | optional | Carbohydrate intake (grams) at timestamp                   |
| `meal_flag`      | optional | Categorical meal annotation                                |
| `activity`       | optional | Activity intensity / duration / heart rate                 |
| `sleep_flag`     | optional | Sleep / wake indicator                                     |
| `sensor_quality` | optional | Warm-up / dropout / compression / artifact flags           |
| `missing_flag`   | optional | Indicator that the row is imputed or sensor-missing        |

The pipeline does **not** assume every dataset has every optional field. The validator
returns a structured report explaining which optional capabilities are unavailable so that
downstream code (e.g. post-meal state labeling) can degrade gracefully.

## Methodology overview

See [`docs/methodology.md`](docs/methodology.md) for full detail. In short:

- **Input representation.** Multichannel time series per patient: glucose, optional insulin,
  optional meals/carbs, optional activity/physiology, temporal/circadian features, and
  sensor-quality flags.
- **Lookback / horizon.** Configurable lookback `L` (default 2 hours) and horizons
  `h ∈ {30, 60} min`.
- **State labeling.** Each prediction window is annotated with one or more state tags
  (stable, rising, falling, rapid rise, rapid decline, hypo-risk, hyper-risk, post-meal,
  overnight, missing-context, high-variability). Thresholds are configurable in
  `configs/state_definitions.yaml`.
- **Risk targets.** From the future window, derive binary labels for hypoglycemia
  (< 70 mg/dL, < 54 mg/dL), hyperglycemia (> 180 mg/dL, > 250 mg/dL), rapid decline, and
  high variability within horizon. Thresholds are configurable.
- **Baselines.** Persistence, rolling-mean, linear regression, optional random forest. A
  `ModelInterface` is defined so that LSTM/Transformer/hybrid models can be added later
  without changing the evaluation runner.
- **Calibration.** Reliability curves, Brier score, ECE, and a conformal-prediction scaffold.
- **Evaluation.** RMSE, MAE, AUROC, AUPRC, Brier, ECE, plus the same metrics
  state-conditioned and patient-level aggregated.

## Metrics

The evaluation module reports:

- **Point-forecast.** RMSE, MAE, optional MAPE.
- **Risk discrimination.** AUROC and AUPRC for each configured risk label.
- **Probabilistic.** Brier score and Brier skill score relative to a prevalence-only model.
- **Calibration.** Reliability curve, ECE, calibration intercept, calibration slope.
- **State-conditioned.** All of the above sliced by state tag.
- **Patient-level.** Aggregated as median and IQR of patient-specific metrics so that one
  long-history patient cannot dominate the score.

The Brier score is treated as the primary probabilistic endpoint because it is a proper
scoring rule; ECE is a secondary scalar summary because it is sensitive to binning. This
follows the calibration tutorial of
[Huang et al. (2020)](https://doi.org/10.1093/jamia/ocz228).

## How to run

The repository is a standard `pip install -e .` Python package.

```bash
git clone https://github.com/<your-org>/state-conditioned-cgm-risk-evaluation.git
cd state-conditioned-cgm-risk-evaluation
python -m venv .venv
# Windows PowerShell:   .venv\Scripts\Activate.ps1
# macOS / Linux:        source .venv/bin/activate
pip install -e ".[dev]"
```

Run the test suite:

```bash
pytest -q
```

Run the baseline pipeline against a CSV that follows the data contract:

```bash
python scripts/run_baseline.py \
    --data path/to/cgm.csv \
    --config configs/baseline.yaml
```

Run the full evaluation and emit a markdown report into `reports/`:

```bash
python scripts/run_evaluation.py --config configs/evaluation.yaml
python scripts/generate_report.py --run reports/<run_id>
```

If no dataset is provided, `generate_report.py` will produce a *protocol-only* report that
clearly states no experiments were run — see `docs/evaluation-protocol.md`.

## Current status

| Component                           | Status                                                |
|-------------------------------------|-------------------------------------------------------|
| Conceptual framing                  | Documented in `docs/` and the source write-up         |
| Data schema and validators          | Implemented; flexible to optional fields              |
| State labeling (config-driven)      | Implemented                                           |
| Risk-target construction            | Implemented                                           |
| Baseline models                     | Persistence, rolling mean, linear regression          |
| Calibration metrics                 | Reliability curve, Brier, ECE                         |
| Conformal-prediction scaffold       | Interface only                                        |
| State-conditioned reporting         | Implemented                                           |
| Empirical results on OhioT1DM       | **Not run**                                           |
| Empirical results on DiaTrend       | **Not run**                                           |
| Empirical results on OpenAPS        | **Not run**                                           |
| Prospective / clinical validation   | **Not run**                                           |

## Limitations

- **No empirical evaluation in this repository.** The associated write-up is a methodological
  protocol, not a modeling paper. No model was trained for it, no dataset was reanalyzed, and
  no prospective clinical outcomes were observed.
- **Dataset access.** OhioT1DM, DiaTrend, and OpenAPS each have their own access procedures
  and governance rules. This repository does not redistribute any patient data.
- **State definitions are not universal.** Thresholds for "rapid rise", "post-meal window",
  "high variability", etc., depend on clinical protocol and dataset. The defaults here are
  reasonable starting points and are surfaced in `configs/state_definitions.yaml` so they
  can be replaced.
- **Calibration in rare-event slices is unstable.** Hypoglycemia below 54 mg/dL may be too
  rare in some subgroups to support strong claims. Calibration curves and ECE are sensitive
  to binning and sample size.
- **Sensor-quality features may be incomplete.** Real-world sensor warm-up, compression
  artifacts, dropouts, and missingness vary by device and protocol; the `sensor_quality`
  field is intentionally permissive.
- **Subgroup analyses are descriptive.** Strong fairness or subgroup-superiority claims
  should not be made from small or demographically imbalanced cohorts.
- **Window-level CIs are not used for primary inference.** 5-minute windows are highly
  autocorrelated; the protocol uses participant-level bootstrap intervals.

See [`docs/safety-and-limitations.md`](docs/safety-and-limitations.md) for the full safety
discussion.

## Safety framing

- This is **research code**.
- It is **not medical advice**.
- It is **not a clinical decision system**.
- It must **not** be used for insulin dosing, carbohydrate prescription, or device-setting
  recommendations.
- It must **not** be used to override or replace manufacturer CGM alarms or
  automated-insulin-delivery algorithms.
- Any future patient-facing use would require **prospective silent validation,
  device-specific verification, human-factors testing, cybersecurity assessment, and
  regulatory analysis**, consistent with FDA guidance on Clinical Decision Support Software.

## Future work

- Add concrete dataset adapters for OhioT1DM, DiaTrend, and OpenAPS (each behind their
  respective data-use agreements).
- Implement a sequence-model baseline (LSTM or temporal convolution) and a hybrid multitask
  model with a regression head and event heads.
- Implement decision-curve / net-benefit analysis for alert policies.
- Integrate participant-level bootstrap confidence intervals into the report generator.
- Implement an alert-simulation harness with cooldowns and episode-level scoring.

## Citation

If you build on this repository or its protocol, please cite the source write-up:

```bibtex
@misc{chouhan2026stateaware,
  author       = {Chouhan, Rishabh},
  title        = {A Proposed Protocol for State-Aware, Calibration-First CGM Risk
                  Prediction in Type 1 Diabetes},
  year         = {2026},
  howpublished = {Research write-up, Georgia Institute of Technology, CS 8903},
  note         = {Methodological protocol; no experiments reported.}
}
```

## License

See [`LICENSE`](LICENSE).
