# Safety and limitations

This is research code. The wording in this document is intentionally conservative.

## Intended use

This repository is a **retrospective research framework** for short-horizon risk
estimation in insulin-treated type 1 diabetes. Its purpose is to evaluate whether
state-aware models can improve the trustworthiness and operational usefulness of
preemptive low- and high-glucose warnings.

## Not intended for

- Autonomous insulin dosing.
- Replacement of manufacturer alarms.
- Overriding commercial CGM or automated-insulin-delivery (AID) systems.
- Patient-facing deployment without prospective and regulatory evaluation.
- Use as a diagnostic, monitoring, or therapeutic decision system.

## Safety chain

CGM decision support operates inside a larger safety chain. The model is one part. The
chain also includes:

- sensor accuracy and interstitial-glucose dynamics,
- factory- or user-calibration assumptions,
- transmitter reliability,
- application behavior and software continuity,
- notification routing and phone-OS compatibility,
- user settings, attention, and trust,
- clinical interpretation and follow-up.

FDA materials show this chain breaking in practice. In February 2025, FDA warned that
smartphone-compatible diabetes devices may fail to deliver critical alerts because of
settings, accessories, low-power or sleep modes, and software-compatibility issues. FDA
later described Dexcom G7 / ONE+ app software-design errors that could lead to missed
"Sensor Failed" alerts; Dexcom G6 / G6 Pro Android app termination that could stop glucose
values, alarms, or alerts; and an Abbott FreeStyle Libre 3 / 3 Plus sensor recall related
to incorrect low readings, with serious injuries and deaths associated with the issue.
These events do not prove that a state-aware model would prevent device failures. They show
why a prediction protocol must include alert delivery, reliability, and human-factors
assumptions instead of reporting model metrics alone.

## Alarm fatigue and user trust

Alarm burden is part of safety. Too many false or repeated alerts can disturb sleep,
increase anxiety, and teach users to ignore alarms. Too few alerts can miss dangerous
events. The alert policy in this repository is therefore prespecified, evaluated at the
**episode level**, and reported in **person-day** terms. A calibrated model is necessary
but not sufficient; the alerting layer must translate probabilities into actions in a way
users can tolerate.

## Limitations of the framework itself

- **No empirical evaluation.** The associated write-up is a protocol, not an empirical
  modeling paper. No model was trained, no dataset was reanalyzed, and no prospective
  clinical outcomes were observed.
- **Small development cohorts.** OhioT1DM contains only 12 participants. Small cohorts
  inflate apparent metric stability and require participant-level uncertainty estimates.
- **Annotation mismatch across datasets.** OhioT1DM is rich; DiaTrend is larger and longer
  but with less detailed lifestyle annotation. The portable-state feature set exists to
  make external validation honest.
- **Distributional concerns with OpenAPS.** OpenAPS users are self-selected and use
  open-source automated insulin delivery, which changes glucose dynamics and alert
  behavior. OpenAPS is treated as a stress-test domain, not a validation cohort.
- **Rare-event calibration.** Hypoglycemia below 54 mg/dL may be too rare in some
  subgroups to support strong claims. ECE is sensitive to binning and sample size.
- **State-feature availability in real use.** Meals may be unlogged, carb estimates may be
  approximate, activity may be unobserved, insulin-on-board may require device-specific
  assumptions, and sensor-quality indicators may be incomplete.
- **No human-factors testing.** No silent prospective validation, user-interface testing,
  alarm-sound or notification testing, caregiver workflow analysis, cybersecurity
  assessment, or regulatory submission has been performed.
- **Scope.** The framework targets T1D decision-support research. It should not be
  generalized to type 2 diabetes, pregnancy, inpatient care, paediatric closed-loop
  control, or fully closed-loop control without separate validation and intended-use
  analysis.

## Regulatory perspective

A future patient-facing implementation may be evaluated as medical-device software or
clinical decision support depending on intended use, user, transparency, and whether the
user can independently review the basis for the recommendation (per FDA guidance on
Clinical Decision Support Software, 2026). This repository **does not make a regulatory
classification claim**. It states only that any future deployment would need
device-specific regulatory analysis, verification, validation, risk management,
cybersecurity assessment, and human-factors testing.

## Ethics, privacy, and governance

- CGM and pump logs are intimate behavioral and medical records. They can reveal sleep,
  meals, activity, work routines, illness, technology use, and treatment patterns.
- Data access should follow dataset-specific governance rules, institutional review
  requirements, and data-minimization principles.
- OpenAPS deserves special attention because it is community-contributed data via Open
  Humans. Any use should freeze and document the release, avoid overstating
  generalizability, and return findings to the community in a timely and transparent way
  where required by the data commons.
