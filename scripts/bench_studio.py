#!/usr/bin/env python3
"""CLI wrapper for MMVII Studio's timed benchmark & load-testing suite.

Examples:
  python scripts/bench_studio.py --preset ci --check-budgets
  python scripts/bench_studio.py --preset medium --json-out bench_medium.json
  python scripts/bench_studio.py --preset ci --compare baseline.json --max-regression-pct 30
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mmvii_studio.bench import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
