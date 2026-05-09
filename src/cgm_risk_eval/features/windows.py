"""Lookback / horizon window construction.

A ``Window`` is one supervised example: the lookback values ending at time
``t``, the future glucose trajectory over the longest configured horizon,
and timestamps for both. The window builder enforces minimum coverage on
both the lookback and the horizon, and skips windows that fall inside sensor
warm-up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd


@dataclass
class WindowSpec:
    """Configuration for window construction."""

    lookback_minutes: int = 120
    horizons_minutes: tuple[int, ...] = (30, 60)
    stride_minutes: int = 5
    sampling_minutes: int = 5
    min_lookback_coverage: float = 0.8
    min_horizon_coverage: float = 0.8

    @property
    def lookback_samples(self) -> int:
        return max(2, int(self.lookback_minutes // max(self.sampling_minutes, 1)) + 1)

    @property
    def max_horizon_minutes(self) -> int:
        return max(self.horizons_minutes)

    @property
    def horizon_samples(self) -> int:
        return max(1, int(self.max_horizon_minutes // max(self.sampling_minutes, 1)))

    @property
    def stride_samples(self) -> int:
        return max(1, int(self.stride_minutes // max(self.sampling_minutes, 1)))

    def horizon_index_for(self, h_minutes: int) -> int:
        if h_minutes not in self.horizons_minutes:
            raise ValueError(f"horizon {h_minutes} not in spec.horizons_minutes")
        return max(1, int(h_minutes // max(self.sampling_minutes, 1)))


@dataclass
class Window:
    patient_id: str
    timestamp: pd.Timestamp
    lookback_glucose: np.ndarray
    lookback_timestamps: np.ndarray
    future_glucose: np.ndarray
    future_timestamps: np.ndarray
    spec: WindowSpec
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    def horizon_value(self, h_minutes: int) -> Optional[float]:
        idx = self.spec.horizon_index_for(h_minutes) - 1
        if idx < 0 or idx >= len(self.future_glucose):
            return None
        v = float(self.future_glucose[idx])
        return v if np.isfinite(v) else None

    def horizon_segment(self, h_minutes: int) -> np.ndarray:
        idx = self.spec.horizon_index_for(h_minutes)
        return self.future_glucose[:idx]


def _coverage(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    return float(np.mean(np.isfinite(arr)))


def build_windows(
    df: pd.DataFrame,
    spec: WindowSpec,
    *,
    extra_columns: Optional[Iterable[str]] = None,
    patients: Optional[Sequence[str]] = None,
    skip_warm_up: bool = True,
    warm_up_column: str = "sensor_quality",
    warm_up_value: str = "warmup",
) -> list[Window]:
    """Build all valid lookback/horizon windows from a preprocessed dataframe.

    The dataframe must already be on a regular cadence matching
    ``spec.sampling_minutes``.
    """
    if df.empty:
        return []

    extras = list(extra_columns or [])
    pids = (
        sorted({str(x) for x in df["patient_id"].unique()})
        if patients is None
        else [str(p) for p in patients]
    )

    out: list[Window] = []
    n_lb = spec.lookback_samples
    n_h = spec.horizon_samples
    stride = spec.stride_samples

    for pid in pids:
        sub = df.loc[df["patient_id"].astype(str) == pid].sort_values("timestamp").reset_index(drop=True)
        if len(sub) < n_lb + n_h:
            continue
        g = sub["glucose_value"].to_numpy(dtype=float)
        ts = sub["timestamp"].to_numpy()
        sq = sub[warm_up_column].astype(str).str.lower().to_numpy() if warm_up_column in sub.columns else None

        for end_idx in range(n_lb - 1, len(sub) - n_h, stride):
            start_idx = end_idx - n_lb + 1
            future_start = end_idx + 1
            future_end = future_start + n_h

            lb = g[start_idx : end_idx + 1]
            fu = g[future_start:future_end]
            lb_ts = ts[start_idx : end_idx + 1]
            fu_ts = ts[future_start:future_end]

            if _coverage(lb) < spec.min_lookback_coverage:
                continue
            if _coverage(fu) < spec.min_horizon_coverage:
                continue
            if skip_warm_up and sq is not None:
                segment = sq[start_idx : end_idx + 1]
                if any(warm_up_value.lower() in str(v) for v in segment):
                    continue

            extra: dict[str, np.ndarray] = {}
            for col in extras:
                if col in sub.columns:
                    extra[col] = sub[col].iloc[start_idx : end_idx + 1].to_numpy()

            out.append(
                Window(
                    patient_id=pid,
                    timestamp=pd.Timestamp(ts[end_idx]),
                    lookback_glucose=lb.copy(),
                    lookback_timestamps=lb_ts.copy(),
                    future_glucose=fu.copy(),
                    future_timestamps=fu_ts.copy(),
                    spec=spec,
                    extra=extra,
                )
            )
    return out
