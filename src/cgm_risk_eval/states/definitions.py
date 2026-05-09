"""State-definition data structures and config loading.

State thresholds are NOT clinically universal. The defaults here are starting
points and should be reviewed for any new study or dataset. See
``configs/state_definitions.yaml`` and ``docs/methodology.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from cgm_risk_eval.utils.config import load_config


DEFAULT_STATE_TAGS: tuple[str, ...] = (
    "stable",
    "rising",
    "falling",
    "rapid_rise",
    "rapid_fall",
    "hypo_recent",
    "hyper_recent",
    "post_hypo_recovery",
    "high_variability",
    "post_meal",
    "post_activity",
    "overnight",
    "missing_context",
    "warm_up",
)


@dataclass
class SlopeThresholds:
    stable_max_abs_slope: float = 1.0
    rising_min_slope: float = 1.0
    falling_max_slope: float = -1.0
    rapid_rise_min_slope: float = 2.0
    rapid_fall_max_slope: float = -2.0


@dataclass
class RiskContext:
    hypo_threshold_mg_dl: float = 70.0
    hyper_threshold_mg_dl: float = 180.0
    lookback_minutes: int = 60
    post_hypo_recovery_minutes: int = 60
    enabled_hypo: bool = True
    enabled_hyper: bool = True


@dataclass
class VariabilityCfg:
    window_minutes: int = 60
    high_threshold_sd_mg_dl: float = 30.0


@dataclass
class MealCfg:
    post_meal_minutes: int = 180
    min_carbs_grams: float = 10.0


@dataclass
class ActivityCfg:
    post_activity_minutes: int = 240


@dataclass
class CircadianCfg:
    overnight_start_hour: int = 23
    overnight_end_hour: int = 7  # exclusive


@dataclass
class SensorQualityCfg:
    max_missing_fraction: float = 0.20
    warm_up_flag_column: str = "sensor_quality"
    warm_up_value: str = "warmup"


@dataclass
class StateDefinitions:
    """Top-level state-definition container.

    Construct via ``load_state_definitions(path)`` to read from YAML; the
    nested dataclasses provide reasonable defaults.
    """

    glucose_units: str = "mg/dL"
    slope_window_minutes: int = 15
    slope: SlopeThresholds = field(default_factory=SlopeThresholds)
    risk_context: RiskContext = field(default_factory=RiskContext)
    variability: VariabilityCfg = field(default_factory=VariabilityCfg)
    meal: MealCfg = field(default_factory=MealCfg)
    activity: ActivityCfg = field(default_factory=ActivityCfg)
    circadian: CircadianCfg = field(default_factory=CircadianCfg)
    sensor_quality: SensorQualityCfg = field(default_factory=SensorQualityCfg)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StateDefinitions":
        slope = SlopeThresholds(**(data.get("slope_thresholds") or {}))

        rc_raw = dict(data.get("risk_context") or {})
        rc = RiskContext(
            hypo_threshold_mg_dl=float(
                (rc_raw.get("hypo_recent") or {}).get("threshold_mg_dl", 70.0)
            ),
            hyper_threshold_mg_dl=float(
                (rc_raw.get("hyper_recent") or {}).get("threshold_mg_dl", 180.0)
            ),
            lookback_minutes=int(
                (rc_raw.get("hypo_recent") or {}).get("lookback_minutes", 60)
            ),
            post_hypo_recovery_minutes=int(rc_raw.get("post_hypo_recovery_minutes", 60)),
            enabled_hypo=bool((rc_raw.get("hypo_recent") or {}).get("enabled", True)),
            enabled_hyper=bool((rc_raw.get("hyper_recent") or {}).get("enabled", True)),
        )

        var = VariabilityCfg(**(data.get("variability") or {}))
        meal = MealCfg(**(data.get("meal") or {}))
        activity = ActivityCfg(**(data.get("activity") or {}))
        circ = CircadianCfg(**(data.get("circadian") or {}))
        sq = SensorQualityCfg(**(data.get("sensor_quality") or {}))

        return cls(
            glucose_units=str(data.get("glucose_units", "mg/dL")),
            slope_window_minutes=int(data.get("slope_window_minutes", 15)),
            slope=slope,
            risk_context=rc,
            variability=var,
            meal=meal,
            activity=activity,
            circadian=circ,
            sensor_quality=sq,
        )


def load_state_definitions(path: str | Path) -> StateDefinitions:
    """Load state definitions from a YAML file."""
    raw = load_config(path)
    return StateDefinitions.from_dict(raw)
