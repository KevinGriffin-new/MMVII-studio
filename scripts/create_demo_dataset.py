#!/usr/bin/env python3
"""Create ready-to-open MMVII Studio demo datasets for tutorials and testing.

Examples:
    python scripts/create_demo_dataset.py --preset drone-multispectral --out ./demo-drone
    python scripts/create_demo_dataset.py --preset close-range-nogps --out ./demo-close-range
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mmvii_studio.demo import DEMO_PRESETS  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate a synthetic MMVII Studio tutorial project.")
    p.add_argument("--preset", choices=sorted(DEMO_PRESETS), required=True,
                   help="Which demo dataset to generate.")
    p.add_argument("--out", type=Path, required=True, help="Output project folder.")
    args = p.parse_args(argv)
    info = DEMO_PRESETS[args.preset](args.out)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
