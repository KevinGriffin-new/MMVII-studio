"""Entry point: ``mmvii-studio [project-folder]`` or ``python -m mmvii_studio``."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


from importlib import metadata as _metadata


def _package_version() -> str:
    try:
        return _metadata.version("mmvii-studio")
    except _metadata.PackageNotFoundError:
        from . import __version__
        return __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mmvii-studio",
        description="MMVII Studio — desktop photogrammetry front end for IGN MMVII.",
    )
    p.add_argument("project", nargs="?", help="Optional project folder containing images to open on startup.")
    p.add_argument("--version", action="version", version=f"%(prog)s {_package_version()}")
    p.add_argument("--mmvii", metavar="PATH", help="Path to an MMVII executable (or MMVII folder) for this session.")
    p.add_argument("--doctor", action="store_true",
                   help="Print detected MMVII, RTKLIB, Metashape, and PROJ status and exit.")
    p.add_argument("--wizard", metavar="FOLDER",
                   help="Inspect photo metadata & companion files in FOLDER and print a recommended photogrammetry workflow.")
    p.add_argument("--json", action="store_true",
                   help="With --wizard, emit machine-readable JSON instead of plain text.")
    p.add_argument("--mcp", action="store_true",
                   help="Run the headless Model Context Protocol (MCP) server over stdio.")
    p.add_argument("-r", "--run-script", metavar="SCRIPT.PY",
                   help="Execute a Python automation script headlessly with studio_api pre-bound and exit.")
    p.add_argument("--bundle-mmvii", metavar="SOURCE",
                   help="Copy MMVII binary and resource folders from SOURCE into Studio's bundled slot and exit.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, qt_args = parser.parse_known_args(argv)

    if args.mmvii:
        from . import env_discovery
        try:
            _, exe = env_discovery.resolve_mmvii_source_root(Path(args.mmvii))
            os.environ["MMVII_BIN"] = str(exe)
        except (FileNotFoundError, ValueError):
            os.environ["MMVII_BIN"] = args.mmvii

    if args.bundle_mmvii:
        from . import env_discovery
        try:
            exe, health = env_discovery.stage_mmvii_bundle(Path(args.bundle_mmvii))
        except (FileNotFoundError, ValueError, OSError) as e:
            print(f"Error bundling MMVII: {e}", file=sys.stderr)
            return 1
        print(f"Bundled MMVII -> {exe}")
        for w in health.warnings:
            print(f"  warning: {w}")
        return 0

    if args.doctor:
        from . import env_discovery
        print(env_discovery.check_environment().summary())
        return 0

    if args.wizard:
        import json
        from . import wizard as wizmod
        try:
            rec = wizmod.classify_project_folder(Path(args.wizard))
        except Exception as e:
            print(f"Wizard error: {e}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(rec.to_dict(), indent=2))
        else:
            print(wizmod.format_recommendation_text(rec))
        return 0

    if args.mcp:
        from . import mcp_server
        return mcp_server.main()

    if args.run_script:
        from . import studio_api
        try:
            studio_api.run_script(
                Path(args.run_script),
                project_root=Path(args.project) if args.project else None,
                script_args=qt_args,
            )
            return 0
        except SystemExit as e:
            return int(e.code) if isinstance(e.code, int) else (0 if e.code is None else 1)
        except Exception as e:
            print(f"Script error ({args.run_script}): {e}", file=sys.stderr)
            return 1

    from PySide6.QtWidgets import QApplication
    from .gui.main_window import MainWindow

    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("MMVII Studio")
    win = MainWindow()
    win.show()
    if args.project:
        win.open_project(Path(args.project))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
