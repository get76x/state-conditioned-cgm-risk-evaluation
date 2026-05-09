"""End-to-end evaluation runner.

The runner glues together preprocessing, window construction, state
labeling, baseline fitting, and metric computation. It is deliberately small
— most logic lives in the underlying modules.

If no dataset path is provided it does not fabricate one. Use
``scripts/generate_report.py`` to emit a protocol-only report in that case.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from cgm_risk_eval.calibration.reliability import reliability_curve
from cgm_risk_eval.data.loaders import load_cgm_table
from cgm_risk_eval.data.preprocessing import preprocess_patient, train_val_test_split
from cgm_risk_eval.features.windows import WindowSpec, build_windows, Window
from cgm_risk_eval.metrics.calibration_metrics import (
    brier_score,
    brier_skill_score,
    expected_calibration_error,
    calibration_intercept_slope,
)
from cgm_risk_eval.metrics.point_forecast import mae, median_absolute_error, rmse
from cgm_risk_eval.metrics.risk_metrics import (
    auprc,
    auroc,
    incident_event_label,
    threshold_event_label,
)
from cgm_risk_eval.metrics.state_conditioned import state_conditioned_table
from cgm_risk_eval.models.baselines import (
    LinearRegressionBaseline,
    PersistenceBaseline,
    RollingMeanBaseline,
)
from cgm_risk_eval.models.interfaces import ModelInterface
from cgm_risk_eval.evaluation.stratified_eval import stratify_predictions
from cgm_risk_eval.states.definitions import StateDefinitions, load_state_definitions
from cgm_risk_eval.utils.config import load_config
from cgm_risk_eval.utils.logging import get_logger, set_seed


LOGGER = get_logger(__name__)


@dataclass
class EvaluationConfig:
    baseline_cfg: Mapping[str, Any]
    evaluation_cfg: Mapping[str, Any]
    state_defs: StateDefinitions

    @classmethod
    def from_paths(
        cls,
        baseline_path: str | Path,
        evaluation_path: Optional[str | Path] = None,
        state_definitions_path: Optional[str | Path] = None,
    ) -> "EvaluationConfig":
        baseline = load_config(baseline_path)
        eval_path = evaluation_path or baseline.get("evaluation_config_path")
        state_path = state_definitions_path or baseline.get("state_definitions_path")
        if eval_path is None or state_path is None:
            raise ValueError(
                "Could not resolve evaluation and state-definition config paths. "
                "Pass them explicitly or set them in baseline.yaml."
            )
        evaluation = load_config(eval_path)
        defs = load_state_definitions(state_path)
        return cls(baseline_cfg=baseline, evaluation_cfg=evaluation, state_defs=defs)


@dataclass
class EvaluationResult:
    """Container for everything produced by a run."""

    run_name: str
    n_train_windows: int
    n_test_windows: int
    n_patients_train: int
    n_patients_test: int
    state_distribution: pd.DataFrame
    point_forecast_metrics: pd.DataFrame
    risk_metrics: pd.DataFrame
    calibration_metrics: pd.DataFrame
    state_conditioned_point: pd.DataFrame
    state_conditioned_risk: pd.DataFrame
    reliability: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "n_train_windows": self.n_train_windows,
            "n_test_windows": self.n_test_windows,
            "n_patients_train": self.n_patients_train,
            "n_patients_test": self.n_patients_test,
            "notes": list(self.notes),
        }


def _make_baseline_models(cfg: Mapping[str, Any]) -> list[ModelInterface]:
    out: list[ModelInterface] = []
    bl = cfg.get("baselines") or {}
    if (bl.get("persistence") or {}).get("enabled", True):
        out.append(PersistenceBaseline())
    rm = bl.get("rolling_mean") or {}
    if rm.get("enabled", True):
        out.append(RollingMeanBaseline(window_minutes=int(rm.get("window_minutes", 30))))
    if (bl.get("linear_regression") or {}).get("enabled", True):
        out.append(LinearRegressionBaseline())
    return out


def _build_y_glucose(
    windows: Sequence[Window],
    horizons: Sequence[int],
) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for h in horizons:
        out[int(h)] = np.array(
            [w.horizon_value(int(h)) if w.horizon_value(int(h)) is not None else np.nan for w in windows],
            dtype=float,
        )
    return out


def _build_y_risk(
    windows: Sequence[Window],
    risk_targets: Sequence[Mapping[str, Any]],
    horizons: Sequence[int],
) -> dict[tuple[str, int], np.ndarray]:
    out: dict[tuple[str, int], np.ndarray] = {}
    for target in risk_targets:
        name = str(target["name"])
        direction = str(target["direction"])
        threshold = float(target["threshold_mg_dl"])
        require_incident = bool(target.get("require_incident", False))
        for h in horizons:
            labels = np.array(
                [
                    incident_event_label(
                        w,
                        direction=direction,  # type: ignore[arg-type]
                        threshold_mg_dl=threshold,
                        horizon_minutes=int(h),
                        require_incident=require_incident,
                    )
                    for w in windows
                ],
                dtype=int,
            )
            out[(name, int(h))] = labels
    return out


def _glucose_to_risk_prob(
    forecasts: Mapping[int, np.ndarray],
    risk_targets: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, int], np.ndarray]:
    """Derive risk probabilities from a continuous forecast.

    The default fallback used when a model does not produce risk probabilities
    directly. Returns a smooth-ish probability via a simple sigmoid centered
    on the threshold, with a fixed scale of 10 mg/dL.

    This is a placeholder, not a calibrated risk model. It exists so that
    every baseline produces *something* for the calibration metrics;
    state-aware models with proper risk heads are expected to do much better.
    """
    SCALE = 10.0
    out: dict[tuple[str, int], np.ndarray] = {}
    for target in risk_targets:
        name = str(target["name"])
        threshold = float(target["threshold_mg_dl"])
        direction = str(target["direction"])
        for h, fc in forecasts.items():
            if direction == "below":
                z = (threshold - fc) / SCALE
            else:
                z = (fc - threshold) / SCALE
            prob = 1.0 / (1.0 + np.exp(-z))
            prob = np.where(np.isfinite(prob), prob, 0.5)
            out[(name, int(h))] = prob
    return out


def run_evaluation(
    cfg: EvaluationConfig,
    *,
    data_path: Optional[str | Path] = None,
    run_name: Optional[str] = None,
) -> EvaluationResult:
    """Run the full pipeline.

    If ``data_path`` is None, returns an :class:`EvaluationResult` with empty
    tables and a note explaining that no dataset was provided. Callers should
    use ``scripts/generate_report.py`` to write the protocol-only report in
    that case.
    """
    run_cfg = cfg.baseline_cfg.get("run") or {}
    seed = int(run_cfg.get("seed", 0))
    set_seed(seed)
    name = run_name or str(run_cfg.get("name") or "run")

    data_cfg = cfg.baseline_cfg.get("data") or {}
    if data_path is None:
        data_path = data_cfg.get("path")
    if data_path is None:
        return EvaluationResult(
            run_name=name,
            n_train_windows=0,
            n_test_windows=0,
            n_patients_train=0,
            n_patients_test=0,
            state_distribution=pd.DataFrame(columns=["state", "count"]),
            point_forecast_metrics=pd.DataFrame(),
            risk_metrics=pd.DataFrame(),
            calibration_metrics=pd.DataFrame(),
            state_conditioned_point=pd.DataFrame(),
            state_conditioned_risk=pd.DataFrame(),
            notes=[
                "No dataset was provided. This run is a protocol-only run.",
                "See docs/evaluation-protocol.md and the source write-up for the proposed protocol.",
            ],
        )

    LOGGER.info("Loading data from %s", data_path)
    df, schema = load_cgm_table(
        data_path,
        fmt=str(data_cfg.get("format", "csv")),
        timestamp_column=str(data_cfg.get("timestamp_column", "timestamp")),
        patient_column=str(data_cfg.get("patient_column", "patient_id")),
        glucose_column=str(data_cfg.get("glucose_column", "glucose_value")),
        glucose_units=str(data_cfg.get("glucose_units", "mg/dL")),
    )
    LOGGER.info("Schema report:\n%s", schema.summary())
    if not schema.ok:
        raise ValueError(
            "Data schema validation failed; see schema report. "
            "Required columns missing: " + str(schema.missing_required)
        )

    pre_cfg = cfg.baseline_cfg.get("preprocessing") or {}
    df = preprocess_patient(
        df,
        sampling_minutes=int(pre_cfg.get("expected_sampling_minutes", 5)),
        resample=bool(pre_cfg.get("resample", True)),
        method=str(pre_cfg.get("resample_method", "linear")),
        max_gap_minutes_for_interpolation=int(pre_cfg.get("max_gap_minutes_for_interpolation", 15)),
    )

    win_cfg = cfg.baseline_cfg.get("windowing") or {}
    eval_cfg = cfg.evaluation_cfg
    horizons = list(eval_cfg.get("horizons_minutes") or win_cfg.get("horizon_minutes") or [30, 60])
    spec = WindowSpec(
        lookback_minutes=int(win_cfg.get("lookback_minutes", 120)),
        horizons_minutes=tuple(int(h) for h in horizons),
        stride_minutes=int(win_cfg.get("stride_minutes", 5)),
        sampling_minutes=int(pre_cfg.get("expected_sampling_minutes", 5)),
        min_lookback_coverage=float(win_cfg.get("min_lookback_coverage", 0.8)),
        min_horizon_coverage=float(win_cfg.get("min_horizon_coverage", 0.8)),
    )

    split_cfg = cfg.baseline_cfg.get("splitting") or {}
    splits = train_val_test_split(
        sorted({str(p) for p in df["patient_id"].unique()}),
        test_fraction=float(split_cfg.get("test_fraction", 0.2)),
        validation_fraction=float(split_cfg.get("validation_fraction", 0.1)),
        seed=seed,
        strategy=str(split_cfg.get("strategy", "patient_grouped")),
    )

    LOGGER.info(
        "Patients: train=%d val=%d test=%d",
        len(splits.train),
        len(splits.validation),
        len(splits.test),
    )

    extra_cols = [c for c in ("carbs", "activity", "sensor_quality", "missing_flag") if c in df.columns]
    train_windows = build_windows(df, spec, extra_columns=extra_cols, patients=splits.train)
    test_windows = build_windows(df, spec, extra_columns=extra_cols, patients=splits.test)
    LOGGER.info("Built %d train and %d test windows", len(train_windows), len(test_windows))

    if not test_windows:
        raise ValueError("No test windows were produced. Check your split / coverage thresholds.")

    y_train = _build_y_glucose(train_windows, horizons)
    y_test = _build_y_glucose(test_windows, horizons)
    risk_targets = list(eval_cfg.get("risk_targets") or [])
    y_risk_test = _build_y_risk(test_windows, risk_targets, horizons)

    models = _make_baseline_models(cfg.baseline_cfg)
    LOGGER.info("Fitting %d baseline models...", len(models))
    fitted: list[ModelInterface] = []
    for m in models:
        try:
            fitted.append(m.fit(train_windows, y_glucose=y_train))
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Skipping %s due to fit error: %s", m.name, exc)
    if not fitted:
        raise RuntimeError("No baseline model could be fit.")

    point_rows: list[dict[str, Any]] = []
    risk_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    reliability_data: dict[str, dict[str, list[float]]] = {}

    state_meta = stratify_predictions(test_windows, defs=cfg.state_defs, sampling_minutes=spec.sampling_minutes)
    tags_to_report = list((eval_cfg.get("stratification") or {}).get("state_tags") or [])

    state_point_frames: list[pd.DataFrame] = []
    state_risk_frames: list[pd.DataFrame] = []

    for m in fitted:
        outputs = m.predict(test_windows, horizons_minutes=horizons)
        forecasts = outputs.glucose or {}
        for h in horizons:
            fc = forecasts.get(int(h))
            if fc is None or len(fc) == 0:
                continue
            yt = y_test[int(h)]
            point_rows.append(
                {
                    "model": m.name,
                    "horizon_min": int(h),
                    "rmse": rmse(yt, fc),
                    "mae": mae(yt, fc),
                    "median_absolute_error": median_absolute_error(yt, fc),
                    "n": int(np.sum(np.isfinite(yt) & np.isfinite(fc))),
                }
            )
            sct = state_conditioned_table(
                y_true=yt,
                predictions={"y_pred": fc},
                state_tags=state_meta["tags"].tolist(),
                metrics={"rmse": rmse, "mae": mae},
                tags_to_report=tags_to_report,
            )
            sct["model"] = m.name
            sct["horizon_min"] = int(h)
            state_point_frames.append(sct)

        prob_map = _glucose_to_risk_prob(forecasts, risk_targets)
        for (target_name, h), prob in prob_map.items():
            yr = y_risk_test.get((target_name, int(h)))
            if yr is None:
                continue
            mask = yr >= 0
            if mask.sum() == 0:
                continue
            risk_rows.append(
                {
                    "model": m.name,
                    "target": target_name,
                    "horizon_min": int(h),
                    "auroc": auroc(yr[mask], prob[mask]),
                    "auprc": auprc(yr[mask], prob[mask]),
                    "prevalence": float(np.mean(yr[mask])),
                    "n": int(mask.sum()),
                }
            )
            cal_fit = calibration_intercept_slope(yr[mask], prob[mask])
            cal_rows.append(
                {
                    "model": m.name,
                    "target": target_name,
                    "horizon_min": int(h),
                    "brier": brier_score(yr[mask], prob[mask]),
                    "brier_skill": brier_skill_score(yr[mask], prob[mask]),
                    "ece": expected_calibration_error(
                        yr[mask],
                        prob[mask],
                        n_bins=int((eval_cfg.get("calibration") or {}).get("reliability_n_bins", 10)),
                        strategy=str((eval_cfg.get("calibration") or {}).get("reliability_strategy", "uniform")),
                    ),
                    "calibration_intercept": cal_fit.intercept,
                    "calibration_slope": cal_fit.slope,
                    "n": int(mask.sum()),
                }
            )

            rc = reliability_curve(
                prob[mask],
                yr[mask].astype(float),
                n_bins=int((eval_cfg.get("calibration") or {}).get("reliability_n_bins", 10)),
                strategy=str((eval_cfg.get("calibration") or {}).get("reliability_strategy", "uniform")),
            )
            key = f"{m.name}::{target_name}::{int(h)}"
            reliability_data[key] = {
                "bin_edges": rc.bin_edges.tolist(),
                "bin_counts": rc.bin_counts.tolist(),
                "bin_mean_predicted": [float(x) for x in rc.bin_mean_predicted],
                "bin_mean_observed": [float(x) for x in rc.bin_mean_observed],
            }

            sct_r = state_conditioned_table(
                y_true=yr,
                predictions={"prob": prob},
                state_tags=state_meta["tags"].tolist(),
                metrics={"brier": brier_score, "auroc": auroc, "auprc": auprc},
                tags_to_report=tags_to_report,
            )
            sct_r["model"] = m.name
            sct_r["target"] = target_name
            sct_r["horizon_min"] = int(h)
            state_risk_frames.append(sct_r)

    tags_exploded = state_meta["tags"].fillna("").str.split(",").apply(lambda xs: [x for x in xs if x])
    flat_tags = [t for row in tags_exploded for t in row]
    if flat_tags:
        state_dist = (
            pd.Series(flat_tags).value_counts().rename_axis("state").reset_index(name="count")
        )
    else:
        state_dist = pd.DataFrame(columns=["state", "count"])

    return EvaluationResult(
        run_name=name,
        n_train_windows=len(train_windows),
        n_test_windows=len(test_windows),
        n_patients_train=len(splits.train),
        n_patients_test=len(splits.test),
        state_distribution=state_dist,
        point_forecast_metrics=pd.DataFrame.from_records(point_rows),
        risk_metrics=pd.DataFrame.from_records(risk_rows),
        calibration_metrics=pd.DataFrame.from_records(cal_rows),
        state_conditioned_point=pd.concat(state_point_frames, ignore_index=True) if state_point_frames else pd.DataFrame(),
        state_conditioned_risk=pd.concat(state_risk_frames, ignore_index=True) if state_risk_frames else pd.DataFrame(),
        reliability=reliability_data,
        notes=[
            "Risk probabilities for non-risk-head baselines are derived via a fixed-scale sigmoid "
            "around the threshold. Calibration figures for those baselines should be interpreted as "
            "diagnostic of the placeholder, not of a real probabilistic model.",
        ],
    )


def cli_run_baseline(argv: Optional[Sequence[str]] = None) -> int:
    """``cgm-run-baseline`` console entry point."""
    parser = argparse.ArgumentParser(prog="cgm-run-baseline")
    parser.add_argument("--config", required=True, help="Path to baseline.yaml")
    parser.add_argument("--evaluation", default=None, help="Path to evaluation.yaml")
    parser.add_argument("--state-definitions", default=None, help="Path to state_definitions.yaml")
    parser.add_argument("--data", default=None, help="Path to CGM CSV/parquet")
    parser.add_argument("--out", default="reports", help="Output directory")
    args = parser.parse_args(argv)

    cfg = EvaluationConfig.from_paths(
        baseline_path=args.config,
        evaluation_path=args.evaluation,
        state_definitions_path=args.state_definitions,
    )
    result = run_evaluation(cfg, data_path=args.data)
    out_root = Path(args.out) / result.run_name
    out_root.mkdir(parents=True, exist_ok=True)
    _write_artifacts(result, out_root)
    LOGGER.info("Wrote artifacts to %s", out_root)
    return 0


def cli_run_evaluation(argv: Optional[Sequence[str]] = None) -> int:
    """``cgm-run-evaluation`` console entry point. Identical entry path for now."""
    return cli_run_baseline(argv)


def _write_artifacts(result: EvaluationResult, out_root: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    if not result.state_distribution.empty:
        result.state_distribution.to_csv(out_root / "state_distribution.csv", index=False)
    if not result.point_forecast_metrics.empty:
        result.point_forecast_metrics.to_csv(out_root / "point_forecast_metrics.csv", index=False)
    if not result.risk_metrics.empty:
        result.risk_metrics.to_csv(out_root / "risk_metrics.csv", index=False)
    if not result.calibration_metrics.empty:
        result.calibration_metrics.to_csv(out_root / "calibration_metrics.csv", index=False)
    if not result.state_conditioned_point.empty:
        result.state_conditioned_point.to_csv(out_root / "state_conditioned_point.csv", index=False)
    if not result.state_conditioned_risk.empty:
        result.state_conditioned_risk.to_csv(out_root / "state_conditioned_risk.csv", index=False)
    if result.reliability:
        with (out_root / "reliability.json").open("w", encoding="utf-8") as f:
            json.dump(result.reliability, f, indent=2)
    summary = result.to_summary_dict()
    with (out_root / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(cli_run_baseline())
