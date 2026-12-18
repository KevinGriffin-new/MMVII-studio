#!/usr/bin/env python3
"""Stage a local MMVII build (binary + shared libs + resource folders) into mmvii_studio/vendor/mmvii/.

Run this before building a Briefcase installer (.dmg / .msi) or to make MMVII Studio
self-contained for photogrammetry users:

    python scripts/bundle_mmvii.py /Users/kevin/code/MMVII
    python scripts/bundle_mmvii.py --auto
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mmvii_studio import env_discovery


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy MMVII binary and runtime resources into MMVII Studio.")
    parser.add_argument("source", nargs="?", help="Path to an MMVII checkout/install folder or MMVII binary.")
    parser.add_argument("--auto", action="store_true", help="Auto-detect an installed MMVII binary on this machine.")
    parser.add_argument("--dest", help=f"Destination bundle directory (default: {env_discovery.BUNDLED_DIR}).")
    args = parser.parse_args(argv)

    src_path: Path | None = None
    if args.source:
        src_path = Path(args.source)
    elif args.auto:
        found = env_discovery.discover_all_mmvii()
        # Prefer a complete (non-bundled) installation
        non_bundled = [item for item in found if item[1] != "bundled with Studio"]
        complete = [item for item in non_bundled if item[2].complete]
        pick = (complete or non_bundled or found)
        if not pick:
            print("No MMVII installation detected automatically. Pass the path to your MMVII folder or binary.",
                  file=sys.stderr)
            return 1
        src_path = pick[0][0]
        print(f"Auto-detected MMVII: {src_path} ({pick[0][1]})")
    else:
        parser.error("Provide an MMVII path or pass --auto.")

    dest = Path(args.dest) if args.dest else None
    exe, health = env_discovery.stage_mmvii_bundle(src_path, dest)
    print(f"Bundled MMVII -> {exe}")
    print(f"  MMVII-RessourceDir:    {'OK' if health.has_resources else 'MISSING'}")
    print(f"  MMVII-LocalParameters: {'OK' if health.has_local_params else 'MISSING'}")
    for w in health.warnings:
        print(f"  warning: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
