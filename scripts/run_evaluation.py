"""Run the full evaluation and write artifacts + report.

Example
-------
::

    python scripts/run_evaluation.py \\
        --config configs/baseline.yaml \\
        --evaluation configs/evaluation.yaml \\
        --state-definitions configs/state_definitions.yaml \\
        --data path/to/cgm.csv \\
        --out reports

If ``--data`` is omitted, the script writes a protocol-only report instead
of fabricating results.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cgm_risk_eval.evaluation.reporting import (  # noqa: E402
    write_markdown_report,
    write_protocol_only_report,
)
from cgm_risk_eval.evaluation.runner import (  # noqa: E402
    EvaluationConfig,
    run_evaluation,
)
from cgm_risk_eval.evaluation.runner import _write_artifacts  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--evaluation", default=None)
    parser.add_argument("--state-definitions", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default="reports")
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
    if result.n_test_windows == 0:
        write_protocol_only_report(out_root / "REPORT.md")
    else:
        write_markdown_report(result, out_root)
    print(f"Wrote artifacts and report to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
