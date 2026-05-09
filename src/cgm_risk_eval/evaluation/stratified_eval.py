"""Helpers for stratified evaluation by patient and by state."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from cgm_risk_eval.features.windows import Window
from cgm_risk_eval.states.definitions import StateDefinitions
from cgm_risk_eval.states.labeling import label_lookback_window


def stratify_predictions(
    windows: Sequence[Window],
    *,
    defs: StateDefinitions,
    sampling_minutes: int = 5,
) -> pd.DataFrame:
    """Build a long-format frame of per-window metadata: patient, time, state tags.

    The returned frame's row order matches ``windows``, so it can be joined
    column-wise with prediction arrays.
    """
    rows: list[dict[str, object]] = []
    for w in windows:
        lookback_df = pd.DataFrame(
            {
                "timestamp": w.lookback_timestamps,
                "patient_id": w.patient_id,
                "glucose_value": w.lookback_glucose,
            }
        )
        for col, arr in w.extra.items():
            lookback_df[col] = arr
        labels = label_lookback_window(
            lookback_df,
            patient_id=w.patient_id,
            timestamp=w.timestamp,
            defs=defs,
            sampling_minutes=sampling_minutes,
        )
        rows.append(
            {
                "patient_id": w.patient_id,
                "timestamp": pd.Timestamp(w.timestamp),
                "tags": ",".join(labels.tags),
                "slope_mg_dl_per_min": labels.slope_mg_dl_per_min,
                "rolling_sd_mg_dl": labels.rolling_sd_mg_dl,
                "missing_fraction": labels.missing_fraction,
            }
        )
    return pd.DataFrame.from_records(rows)


def patient_level_metric(
    metric_per_window: np.ndarray,
    patient_ids: Sequence[str],
) -> pd.DataFrame:
    """Aggregate a per-window metric to one row per patient (mean)."""
    df = pd.DataFrame({"patient_id": list(patient_ids), "value": np.asarray(metric_per_window, dtype=float)})
    return df.groupby("patient_id", as_index=False)["value"].mean()
