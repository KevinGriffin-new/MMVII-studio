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
    parser = argparse.ArgumentParser(
        description="Copy MMVII (and optional RTKLIB) binaries, dylibs, and runtime resources into MMVII Studio."
    )
    parser.add_argument("source", nargs="?", help="Path to an MMVII checkout/install folder or MMVII binary.")
    parser.add_argument("--auto", action="store_true", help="Auto-detect an installed MMVII binary on this machine.")
    parser.add_argument("--dest", help=f"Destination MMVII bundle directory (default: {env_discovery.BUNDLED_DIR}).")
    parser.add_argument("--rtklib", help="Optional path to rnx2rtkp binary or directory containing rnx2rtkp/convbin.")
    parser.add_argument("--auto-rtklib", action="store_true", help="Auto-detect and bundle rnx2rtkp (and convbin) from PATH.")
    parser.add_argument("--rtklib-dest", help=f"Destination RTKLIB bundle directory (default: {env_discovery.BUNDLED_RTKLIB_DIR}).")
    parser.add_argument("--no-relocate", action="store_true", help="Skip macOS dylib relocation into vendor/*/lib/.")
    parser.add_argument("--verify", action="store_true", help="Fail if macOS Mach-O binaries retain non-system external dylib paths.")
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
    elif not (args.rtklib or args.auto_rtklib):
        parser.error("Provide an MMVII path, --auto, --rtklib, or --auto-rtklib.")

    relocate = not args.no_relocate
    bundled_roots: list[Path] = []

    if src_path is not None:
        dest = Path(args.dest) if args.dest else None
        exe, health = env_discovery.stage_mmvii_bundle(src_path, dest, relocate_dylibs=relocate)
        root = exe.parent.parent
        bundled_roots.append(root)
        lib_dir = root / "lib"
        dylib_count = len([p for p in lib_dir.iterdir() if p.is_file() and not p.is_symlink()]) if lib_dir.is_dir() else 0
        print(f"Bundled MMVII -> {exe}")
        print(f"  MMVII-RessourceDir:    {'OK' if health.has_resources else 'MISSING'}")
        print(f"  MMVII-LocalParameters: {'OK' if health.has_local_params else 'MISSING'}")
        if dylib_count:
            print(f"  Relocated dylibs:      {dylib_count} in {lib_dir}")
        for w in health.warnings:
            print(f"  warning: {w}")

    rtk_src: Path | None = None
    if args.rtklib:
        rtk_src = Path(args.rtklib)
    elif args.auto_rtklib:
        from mmvii_studio import rtklib as rtkmod
        found_rtk = rtkmod.find_rnx2rtkp()
        if found_rtk:
            rtk_src = Path(found_rtk)
            print(f"Auto-detected RTKLIB: {rtk_src}")
        else:
            print("warning: rnx2rtkp not found on PATH; skipping RTKLIB bundle.", file=sys.stderr)

    if rtk_src is not None:
        rtk_dest = Path(args.rtklib_dest) if args.rtklib_dest else None
        staged_rnx, staged_bins = env_discovery.stage_rtklib_bundle(rtk_src, rtk_dest, relocate_dylibs=relocate)
        bundled_roots.append(staged_rnx.parent.parent)
        print(f"Bundled RTKLIB -> {', '.join(str(p) for p in staged_bins)}")

    if bundled_roots:
        notices = REPO_ROOT / "THIRD_PARTY_LICENSES.txt"
        if notices.is_file():
            vendor_parent = bundled_roots[0].parent
            dst_notices = vendor_parent / "THIRD_PARTY_LICENSES.txt"
            if notices.resolve() != dst_notices.resolve():
                import shutil
                shutil.copy2(notices, dst_notices)

    if args.verify:
        import platform
        if platform.system() == "Darwin":
            issues: list[str] = []
            for root in bundled_roots:
                issues.extend(env_discovery.verify_macos_bundle_portable(root))
            if issues:
                print("ERROR: Non-portable external dylib dependencies remain:", file=sys.stderr)
                for item in issues:
                    print(f"  - {item}", file=sys.stderr)
                return 2
            print("Portability check: OK (zero non-system external dylib references)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
