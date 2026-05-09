"""Run the baseline pipeline against a CGM table.

Example
-------
::

    python scripts/run_baseline.py \\
        --config configs/baseline.yaml \\
        --data path/to/cgm.csv \\
        --out reports
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure ``src/`` is importable when running directly from a checkout.
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cgm_risk_eval.evaluation.runner import cli_run_baseline  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(cli_run_baseline())
