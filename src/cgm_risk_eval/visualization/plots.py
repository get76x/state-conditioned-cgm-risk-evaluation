"""Lightweight matplotlib helpers.

Plots are intentionally minimal. The repository's primary outputs are tables
and reports; plots are convenience artifacts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # noqa: E402  (headless-safe for CI / scripts)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cgm_risk_eval.calibration.reliability import ReliabilityCurve


def plot_reliability_curve(
    rc: ReliabilityCurve,
    *,
    title: str = "Reliability curve",
    out_path: Optional[str | Path] = None,
):
    """Plot one reliability curve. Returns the matplotlib ``Figure``."""
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect")
    mp = rc.bin_mean_predicted
    mo = rc.bin_mean_observed
    counts = rc.bin_counts
    keep = counts > 0
    ax.plot(mp[keep], mo[keep], marker="o", linewidth=1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    return fig


def plot_state_distribution(
    state_table: pd.DataFrame,
    *,
    tag_column: str = "state",
    count_column: str = "count",
    title: str = "State distribution",
    out_path: Optional[str | Path] = None,
):
    """Bar chart of state counts. Returns the ``Figure``."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    df = state_table[[tag_column, count_column]].copy()
    df = df[df[tag_column] != "overall"]
    df = df.sort_values(count_column, ascending=False)
    ax.bar(df[tag_column], df[count_column])
    ax.set_xlabel("State tag")
    ax.set_ylabel("Window count")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    return fig


def plot_glucose_trace(
    timestamps: Iterable,
    glucose_mg_dl: Sequence[float],
    *,
    overlays: Optional[dict[str, Sequence[float]]] = None,
    title: str = "CGM trace",
    out_path: Optional[str | Path] = None,
):
    """Plot a single CGM trace with optional overlay series."""
    ts = pd.to_datetime(list(timestamps))
    g = np.asarray(glucose_mg_dl, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(ts, g, label="CGM")
    if overlays:
        for name, values in overlays.items():
            ax.plot(ts, np.asarray(values, dtype=float), label=name, alpha=0.7)
    ax.axhline(70, linestyle="--", linewidth=0.8, color="red", alpha=0.6)
    ax.axhline(180, linestyle="--", linewidth=0.8, color="red", alpha=0.6)
    ax.set_ylabel("Glucose (mg/dL)")
    ax.set_xlabel("Time")
    ax.set_title(title)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    return fig
