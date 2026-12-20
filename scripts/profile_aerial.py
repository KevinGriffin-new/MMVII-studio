"""Run each aerial validation command in its own process and record wall time and peak RSS."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def measure(command):
    start = time.perf_counter()
    result = subprocess.run(command, check=False)
    return {"seconds": round(time.perf_counter() - start, 3), "exit_code": result.returncode}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full-sparse", action="store_true", help="Profile the 444-camera sparse run only")
    parser.add_argument("--link-images", action="store_true", help="Link photos for --full-sparse")
    args = parser.parse_args()
    if args.link_images and not args.full_sparse:
        parser.error("--link-images requires --full-sparse")
    args.output.mkdir(parents=True)
    project = args.output / "project"
    products = args.output / "products"
    stages = {"sparse": ("check_aerial.py", args.data, project),
              "products": ("check_aerial_products.py", args.data, project, products)}
    if args.full_sparse:
        stages = {"full_sparse": ("check_aerial_block.py", args.data, "--reconstruct", project)}
        if args.link_images:
            stages["full_sparse"] += ("--link-images",)
    report = {}
    for stage, (script, *paths) in stages.items():
        metrics = args.output / (stage + ".json")
        report[stage] = measure([sys.executable, __file__, "_stage", metrics, script, *paths])
        if metrics.exists():
            report[stage].update(json.loads(metrics.read_text()))
        (args.output / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
        if report[stage]["exit_code"]:
            raise SystemExit(report[stage]["exit_code"])


def run_stage():
    import runpy

    metrics = Path(sys.argv[2])
    script = Path(__file__).with_name(sys.argv[3])
    sys.argv = [str(script), *sys.argv[4:]]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        if sys.platform.startswith(("linux", "darwin")):
            import resource
            unit = 1024 ** 2 if sys.platform == "darwin" else 1024
            peaks = {name: round(resource.getrusage(who).ru_maxrss / unit, 2)
                     for name, who in (("python_peak_mib", resource.RUSAGE_SELF),
                                       ("child_peak_mib", resource.RUSAGE_CHILDREN))}
            metrics.write_text(json.dumps(peaks) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_stage"]:
        run_stage()
    else:
        main()
