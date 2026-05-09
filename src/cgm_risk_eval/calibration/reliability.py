"""Reliability curves for binary risk probabilities.

A reliability curve compares **predicted probabilities** (binned) to
**observed event rates** within each bin. A perfectly calibrated model lies
on the y = x diagonal. See ``docs/methodology.md`` and Huang et al., "A
tutorial on calibration measurements and calibration models for clinical
prediction models", JAMIA 27(4):621-633, 2020.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass
class ReliabilityCurve:
    """Reliability-curve summary.

    Attributes
    ----------
    bin_edges:
        Bin edges of length ``n_bins + 1``.
    bin_counts:
        Number of samples in each bin.
    bin_mean_predicted:
        Mean predicted probability in each bin (NaN for empty bins).
    bin_mean_observed:
        Observed event rate in each bin (NaN for empty bins).
    """

    bin_edges: np.ndarray
    bin_counts: np.ndarray
    bin_mean_predicted: np.ndarray
    bin_mean_observed: np.ndarray
    strategy: str

    @property
    def n_bins(self) -> int:
        return len(self.bin_edges) - 1


def reliability_curve(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    *,
    n_bins: int = 10,
    strategy: Literal["uniform", "quantile"] = "uniform",
) -> ReliabilityCurve:
    """Compute a reliability curve.

    Parameters
    ----------
    probabilities:
        1-D array of predicted probabilities in [0, 1].
    outcomes:
        1-D array of binary outcomes in {0, 1}.
    n_bins:
        Number of bins.
    strategy:
        ``"uniform"`` for equal-width bins on [0, 1]; ``"quantile"`` for
        equal-mass bins.
    """
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if p.shape != y.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {y.shape}")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if len(p) == 0:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        empty = np.full(n_bins, np.nan)
        return ReliabilityCurve(
            bin_edges=edges,
            bin_counts=np.zeros(n_bins, dtype=int),
            bin_mean_predicted=empty,
            bin_mean_observed=empty,
            strategy=strategy,
        )

    p = np.clip(p, 0.0, 1.0)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] = 0.0
        edges[-1] = 1.0
        edges = np.unique(edges)
        if len(edges) < 2:
            edges = np.array([0.0, 1.0])
    else:
        raise ValueError(f"Unsupported strategy: {strategy!r}")

    bin_idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    n_bins_eff = len(edges) - 1
    counts = np.zeros(n_bins_eff, dtype=int)
    mean_p = np.full(n_bins_eff, np.nan)
    mean_y = np.full(n_bins_eff, np.nan)
    for b in range(n_bins_eff):
        mask = bin_idx == b
        counts[b] = int(mask.sum())
        if counts[b] > 0:
            mean_p[b] = float(p[mask].mean())
            mean_y[b] = float(y[mask].mean())

    return ReliabilityCurve(
        bin_edges=edges,
        bin_counts=counts,
        bin_mean_predicted=mean_p,
        bin_mean_observed=mean_y,
        strategy=strategy,
    )
