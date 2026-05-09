"""Evaluation runner, stratified eval, and reporting helpers."""

from cgm_risk_eval.evaluation.runner import (
    EvaluationConfig,
    EvaluationResult,
    run_evaluation,
)
from cgm_risk_eval.evaluation.stratified_eval import (
    stratify_predictions,
)
from cgm_risk_eval.evaluation.reporting import (
    write_markdown_report,
    write_protocol_only_report,
)

__all__ = [
    "EvaluationConfig",
    "EvaluationResult",
    "run_evaluation",
    "stratify_predictions",
    "write_markdown_report",
    "write_protocol_only_report",
]
