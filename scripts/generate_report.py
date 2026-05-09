"""Emit a markdown report.

Without arguments, writes a protocol-only report at
``reports/PROTOCOL_ONLY.md`` that explicitly states no experiments were run.

Example
-------
::

    python scripts/generate_report.py --out reports/PROTOCOL_ONLY.md
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cgm_risk_eval.evaluation.reporting import cli_generate_report  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(cli_generate_report())
