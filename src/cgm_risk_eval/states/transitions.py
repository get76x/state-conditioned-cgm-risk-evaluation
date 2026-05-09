"""Episode detection for hypoglycemia / hyperglycemia threshold crossings.

Episode definitions follow the protocol in ``docs/evaluation-protocol.md``:

- A low-glucose episode is at least ``consecutive_below_threshold_required``
  consecutive samples below the threshold after at least
  ``minimum_above_threshold_minutes`` above the threshold. The first
  below-threshold sample is the episode onset; the second confirms.
- A high-glucose episode is defined analogously for ``> threshold``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import pandas as pd


@dataclass
class Episode:
    """One detected threshold-crossing episode."""

    patient_id: str
    direction: str  # "below" or "above"
    threshold_mg_dl: float
    onset: pd.Timestamp
    confirmed: pd.Timestamp
    end: pd.Timestamp
    duration_minutes: float


def _resolved_index(values: np.ndarray, in_episode: np.ndarray, start: int, direction: str, threshold: float) -> int:
    """Return the index where the episode resolves (first sample back across threshold).

    If the episode never resolves within ``values``, returns ``len(values) - 1``.
    """
    n = len(values)
    for i in range(start, n):
        v = values[i]
        if not np.isfinite(v):
            continue
        if direction == "below" and v >= threshold:
            return i
        if direction == "above" and v <= threshold:
            return i
    return n - 1


def detect_episodes(
    df: pd.DataFrame,
    *,
    direction: str = "below",
    threshold_mg_dl: float = 70.0,
    consecutive_required: int = 2,
    minimum_clear_minutes: float = 15.0,
    sampling_minutes: int = 5,
) -> list[Episode]:
    """Detect episodes for one or many patients.

    Parameters
    ----------
    df:
        Must contain ``patient_id``, ``timestamp``, ``glucose_value``.
    direction:
        ``"below"`` for hypoglycemia or ``"above"`` for hyperglycemia.
    threshold_mg_dl:
        Threshold value.
    consecutive_required:
        Number of consecutive across-threshold samples required to confirm.
    minimum_clear_minutes:
        The patient must be on the safe side of the threshold for at least
        this many minutes immediately before onset for the episode to count.
    sampling_minutes:
        Cadence of the input table.
    """
    if direction not in {"below", "above"}:
        raise ValueError(f"direction must be 'below' or 'above', got {direction!r}")
    if consecutive_required < 1:
        raise ValueError("consecutive_required must be >= 1")
    if df.empty:
        return []

    minimum_clear_samples = max(1, int(minimum_clear_minutes // max(sampling_minutes, 1)))

    out: list[Episode] = []
    for pid, sub in df.groupby("patient_id", sort=False):
        sub = sub.sort_values("timestamp").reset_index(drop=True)
        g = sub["glucose_value"].to_numpy(dtype=float)
        ts = sub["timestamp"].to_numpy()

        across = (g < threshold_mg_dl) if direction == "below" else (g > threshold_mg_dl)
        i = 0
        n = len(g)
        while i < n:
            if not across[i]:
                i += 1
                continue
            run_end = i
            while run_end + 1 < n and across[run_end + 1]:
                run_end += 1
            run_len = run_end - i + 1
            if run_len >= consecutive_required:
                clear_lookback = max(0, i - minimum_clear_samples)
                clear_window = across[clear_lookback:i]
                clear_ok = (len(clear_window) >= minimum_clear_samples) and (not np.any(clear_window))
                if clear_ok or i == 0:
                    onset_idx = i
                    confirm_idx = i + consecutive_required - 1
                    resolve_idx = _resolved_index(g, across, run_end + 1, direction, threshold_mg_dl)
                    duration = float(
                        (pd.Timestamp(ts[resolve_idx]) - pd.Timestamp(ts[onset_idx])).total_seconds() / 60.0
                    )
                    out.append(
                        Episode(
                            patient_id=str(pid),
                            direction=direction,
                            threshold_mg_dl=float(threshold_mg_dl),
                            onset=pd.Timestamp(ts[onset_idx]),
                            confirmed=pd.Timestamp(ts[confirm_idx]),
                            end=pd.Timestamp(ts[resolve_idx]),
                            duration_minutes=duration,
                        )
                    )
            i = run_end + 1
    return out


def iter_episodes_per_patient(episodes: Sequence[Episode]) -> Iterator[tuple[str, list[Episode]]]:
    """Group episodes by patient id."""
    by_pid: dict[str, list[Episode]] = {}
    for ep in episodes:
        by_pid.setdefault(ep.patient_id, []).append(ep)
    for pid in sorted(by_pid):
        yield pid, by_pid[pid]
