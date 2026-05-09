"""State-conditioned metric utilities.

The core idea is to compute the same metric across windows tagged with each
state and report the result as a long-format table. Because tags are
non-exclusive (one window may have several state tags simultaneously), each
window contributes to every tag it carries.
"""

from __future__ import annotations

from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


MetricFn = Callable[..., float]


def _explode_tag_strings(tags: Iterable) -> list[set[str]]:
    out: list[set[str]] = []
    for t in tags:
        if t is None or (isinstance(t, float) and np.isnan(t)):
            out.append(set())
            continue
        if isinstance(t, str):
            parts = [p.strip() for p in t.split(",") if p.strip()]
            out.append(set(parts))
        else:
            out.append({str(p) for p in t})
    return out


def group_metric_by_state(
    metric: MetricFn,
    *,
    y_true: np.ndarray,
    y_pred_or_prob: np.ndarray,
    state_tags: Iterable,
    tags_to_report: Sequence[str],
    overall_label: str = "overall",
    min_count: int = 5,
    metric_name: str = "metric",
) -> pd.DataFrame:
    """Compute ``metric`` overall and within each state in ``tags_to_report``.

    Parameters
    ----------
    metric:
        Callable accepting ``(y_true, y_pred_or_prob)`` and returning a float.
    y_true, y_pred_or_prob:
        Aligned 1-D arrays.
    state_tags:
        Iterable of the same length as ``y_true``. Each element can be a
        comma-separated string, a list/set of strings, or NaN.
    tags_to_report:
        Which state tags to include as rows in the output table.
    overall_label:
        Label used for the unconditioned ("all windows") row.
    min_count:
        Tags with fewer than this many windows are still reported, but with
        ``count`` populated and ``metric_name`` set to NaN. This prevents
        spurious metrics on very small slices.
    """
    y = np.asarray(y_true)
    yp = np.asarray(y_pred_or_prob)
    if y.shape != yp.shape:
        raise ValueError(f"shape mismatch: {y.shape} vs {yp.shape}")

    tag_sets = _explode_tag_strings(state_tags)
    if len(tag_sets) != len(y):
        raise ValueError("state_tags must have same length as y_true")

    rows: list[dict[str, object]] = []
    overall_value = metric(y, yp)
    rows.append({"state": overall_label, "count": int(len(y)), metric_name: float(overall_value)})

    for tag in tags_to_report:
        mask = np.array([tag in s for s in tag_sets], dtype=bool)
        count = int(mask.sum())
        if count == 0:
            rows.append({"state": tag, "count": 0, metric_name: float("nan")})
            continue
        if count < min_count:
            rows.append({"state": tag, "count": count, metric_name: float("nan")})
            continue
        value = metric(y[mask], yp[mask])
        rows.append({"state": tag, "count": count, metric_name: float(value)})

    return pd.DataFrame.from_records(rows)


def state_conditioned_table(
    *,
    y_true: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    state_tags: Iterable,
    metrics: Mapping[str, MetricFn],
    tags_to_report: Sequence[str],
    min_count: int = 5,
) -> pd.DataFrame:
    """Build a wide table of metrics x states for one set of predictions.

    Parameters
    ----------
    y_true:
        Ground-truth values.
    predictions:
        ``{prediction_name: array}`` to evaluate. For point-forecast metrics
        a single ``"y_pred"`` entry is typical; for probabilistic metrics a
        single ``"prob"`` entry is typical.
    state_tags:
        Per-window state tags (see :func:`group_metric_by_state`).
    metrics:
        ``{metric_name: callable(y_true, y_pred) -> float}``.
    tags_to_report:
        Which state tags to include as rows.
    min_count:
        Slices smaller than this are reported with ``count`` but NaN metric.
    """
    if not predictions:
        raise ValueError("predictions must be non-empty.")
    if len(predictions) > 1 and len(metrics) > 1:
        raise ValueError(
            "state_conditioned_table accepts either many metrics with one prediction "
            "vector, or many prediction vectors with one metric, not both."
        )

    out_frames: list[pd.DataFrame] = []
    for pred_name, yp in predictions.items():
        for metric_name, fn in metrics.items():
            df = group_metric_by_state(
                fn,
                y_true=y_true,
                y_pred_or_prob=yp,
                state_tags=state_tags,
                tags_to_report=tags_to_report,
                min_count=min_count,
                metric_name=metric_name,
            )
            df["prediction"] = pred_name
            out_frames.append(df)
    out = pd.concat(out_frames, ignore_index=True)
    cols = ["prediction", "state", "count"] + [c for c in out.columns if c not in {"prediction", "state", "count"}]
    return out[cols]
