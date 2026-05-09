# Data card template

Use this template to document any dataset processed by this repository. Adapt
freely; the goal is honest, structured documentation. Inspired by the
"Datasheets for Datasets" and Hugging Face dataset-card conventions.

> ⚠️ This repository does **not** redistribute patient data. Each dataset must
> be obtained through its own data-use agreement.

---

## 1. Dataset identity

- **Name.**
- **Version / release date.**
- **Source / link.**
- **Custodian or governance body.**
- **Access procedure.** (How does a researcher obtain it? Any DUA, IRB, or
  Data Commons membership required?)
- **License or use terms.**

## 2. Population

- Number of participants.
- Diabetes type(s) represented.
- Age range / pediatric vs adult.
- Pregnancy status (if relevant).
- Geography / clinical site(s).
- Inclusion / exclusion criteria.
- Demographic distribution (sex, race/ethnicity, socioeconomic indicators) — note
  imbalances and that strong subgroup claims should not be made on small cohorts.

## 3. Time coverage and sampling

- Total CGM days. Mean / median per participant.
- CGM device(s) and firmware versions.
- Sampling interval (e.g., 5 minutes).
- Are timestamps timezone-aware? Local time or UTC?
- Known data gaps / sensor warm-up handling.

## 4. Channels available

For each channel, mark whether it is present and how complete it is.

| Channel              | Present? | Notes (units, encoding, completeness)                         |
|----------------------|----------|----------------------------------------------------------------|
| `glucose_value`      |          | mg/dL or mmol/L? converted by loader?                          |
| `insulin_basal`      |          | rate (U/hr) or delivered units in interval?                    |
| `insulin_bolus`      |          | recorded vs requested? bolus type (meal/correction)?           |
| `carbs`              |          | grams; per-meal or per-bolus association?                      |
| `meal_flag`          |          | self-report? validated?                                        |
| `activity`           |          | accelerometer / heart rate / self-report? sampling rate?       |
| `sleep_flag`         |          | wearable-derived or self-report?                               |
| `sensor_quality`     |          | warm-up / dropout / compression / artifact flags?              |
| `missing_flag`       |          | imputed vs sensor-missing distinguishable?                     |
| Temporal / circadian |          | derivable from timestamp (always)                              |

## 5. Preprocessing performed by the dataset provider

- Already-resampled?
- Already-imputed?
- Outlier removal?
- Sensor calibration applied?
- Demographic harmonization?

## 6. Labels and events

- What ground-truth events are available? (insulin events, meals, exercise, illness,
  stress, sleep, etc.)
- Are hypoglycemia / hyperglycemia events labeled or derived from CGM crossings?
- Are alert / alarm events recorded?

## 7. Known limitations and biases

- Selection bias (e.g., open-source AID users in OpenAPS).
- Annotation bias (e.g., self-reported meals).
- Device bias (one CGM brand, one pump brand).
- Missingness patterns and their correlations (overnight vs daytime, etc.).
- Demographic representativeness.

## 8. Ethical and governance notes

- IRB / ethics approval status of the original data collection.
- Special governance requirements (e.g., Data Commons reciprocity).
- Data minimization considerations: what fields are not needed for the analysis
  and should not be loaded?

## 9. Citation

How should the dataset be cited in publications?
