"""Run each aerial validation command in its own process and record per-sub-stage wall time and RSS."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _machine_info() -> dict:
    """Collect reproducible host metadata for benchmark attribution tables."""
    info: dict[str, object] = {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
    ram_bytes = _total_ram_bytes()
    if ram_bytes is not None:
        info["ram_gib"] = round(ram_bytes / (1024 ** 3), 2)
    return info


def _total_ram_bytes() -> int | None:
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) * 1024
        elif sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            return int(out)
        elif sys.platform == "win32":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemStatus(dwLength=ctypes.sizeof(_MemStatus))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
    except Exception:
        return None
    return None


def _current_rss_mib() -> float | None:
    """Return current resident set size of this Python process in MiB, when supported."""
    try:
        if sys.platform.startswith("linux"):
            fields = Path("/proc/self/statm").read_text(encoding="utf-8").split()
            return round(int(fields[1]) * os.sysconf("SC_PAGE_SIZE") / (1024 ** 2), 2)
        if sys.platform == "darwin":
            out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
            return round(int(out) / 1024.0, 2)
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class _ProcMem(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pm = _ProcMem(cb=ctypes.sizeof(_ProcMem))
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pm), pm.cb):
                return round(pm.WorkingSetSize / (1024 ** 2), 2)
    except Exception:
        return None
    return None


def _peak_rss_mib() -> dict[str, float]:
    """Return high-water RSS in MiB, keeping Python and native child peaks separate."""
    if sys.platform.startswith(("linux", "darwin")):
        import resource

        unit = 1024 ** 2 if sys.platform == "darwin" else 1024
        return {
            name: round(resource.getrusage(who).ru_maxrss / unit, 2)
            for name, who in (
                ("python_peak_mib", resource.RUSAGE_SELF),
                ("child_peak_mib", resource.RUSAGE_CHILDREN),
            )
        }
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcMem(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pm = _ProcMem(cb=ctypes.sizeof(_ProcMem))
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pm), pm.cb):
                return {"python_peak_mib": round(pm.PeakWorkingSetSize / (1024 ** 2), 2)}
        except Exception:
            pass
    return {}


@dataclass
class _SubStageBucket:
    name: str
    parent: str | None = None
    calls: int = 0
    seconds: float = 0.0
    rss_before_mib: float | None = None
    rss_after_mib: float | None = None
    rss_max_mib: float | None = None
    python_peak_before_mib: float | None = None
    python_peak_after_mib: float | None = None
    python_peak_delta_mib: float = 0.0
    python_peak_self_delta_mib: float = 0.0
    child_peak_after_mib: float | None = None
    child_peak_delta_mib: float = 0.0

    def to_dict(self) -> dict:
        out: dict[str, object] = {
            "name": self.name,
            "calls": self.calls,
            "seconds": round(self.seconds, 4),
        }
        if self.parent:
            out["parent"] = self.parent
        if self.rss_before_mib is not None:
            out["rss_before_mib"] = self.rss_before_mib
        if self.rss_after_mib is not None:
            out["rss_after_mib"] = self.rss_after_mib
        if self.rss_max_mib is not None:
            out["rss_max_mib"] = self.rss_max_mib
        if self.python_peak_before_mib is not None:
            out["python_peak_before_mib"] = self.python_peak_before_mib
        if self.python_peak_after_mib is not None:
            out["python_peak_after_mib"] = self.python_peak_after_mib
            out["python_peak_delta_mib"] = round(self.python_peak_delta_mib, 2)
            out["python_peak_self_delta_mib"] = round(self.python_peak_self_delta_mib, 2)
        if self.child_peak_after_mib is not None:
            out["child_peak_after_mib"] = self.child_peak_after_mib
            out["child_peak_delta_mib"] = round(self.child_peak_delta_mib, 2)
        return out


class StageRecorder:
    """Lightweight non-invasive timer and RSS sampler for sub-stage attribution."""

    def __init__(self):
        self._buckets: dict[str, _SubStageBucket] = {}
        self._stack: list[tuple[str, float]] = []

    def current_parent(self) -> str | None:
        return self._stack[-1][0] if self._stack else None

    def _invoke(self, name: str, fn, args: tuple, kwargs: dict, *, sample_live_rss: bool = True):
        parent = self._stack[-1][0] if self._stack else None
        bucket = self._buckets.get(name)
        if bucket is None:
            bucket = _SubStageBucket(name=name, parent=parent)
            self._buckets[name] = bucket

        peaks_before = _peak_rss_mib()
        py_before = peaks_before.get("python_peak_mib")
        ch_before = peaks_before.get("child_peak_mib")
        rss_before = _current_rss_mib() if sample_live_rss else None
        if bucket.calls == 0:
            bucket.rss_before_mib = rss_before
            bucket.python_peak_before_mib = py_before

        self._stack.append((name, 0.0))
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            _, nested_py_delta = self._stack.pop()
            peaks_after = _peak_rss_mib()
            py_after = peaks_after.get("python_peak_mib")
            ch_after = peaks_after.get("child_peak_mib")
            rss_after = _current_rss_mib() if sample_live_rss else None

            bucket.calls += 1
            bucket.seconds += dt
            if rss_after is not None:
                bucket.rss_after_mib = rss_after
                bucket.rss_max_mib = max(rss_after, bucket.rss_max_mib or 0.0)
                if rss_before is not None:
                    bucket.rss_max_mib = max(bucket.rss_max_mib, rss_before)
            if py_after is not None:
                bucket.python_peak_after_mib = py_after
                if py_before is not None and py_after > py_before:
                    inc_delta = py_after - py_before
                    bucket.python_peak_delta_mib += inc_delta
                    bucket.python_peak_self_delta_mib += max(0.0, inc_delta - nested_py_delta)
                    if self._stack:
                        p_name, p_nested = self._stack[-1]
                        self._stack[-1] = (p_name, p_nested + inc_delta)
            if ch_after is not None:
                bucket.child_peak_after_mib = ch_after
                if ch_before is not None and ch_after > ch_before:
                    bucket.child_peak_delta_mib += ch_after - ch_before

    def record_call(self, name: str, fn, /, *args, **kwargs):
        return self._invoke(name, fn, args, kwargs)

    def wrap(self, obj, attr: str, name: str | None = None, *, sample_live_rss: bool = True):
        orig = getattr(obj, attr)
        label = name or attr

        def wrapped(*args, **kwargs):
            return self._invoke(label, orig, args, kwargs, sample_live_rss=sample_live_rss)

        setattr(obj, attr, wrapped)

    def to_list(self) -> list[dict]:
        return [b.to_dict() for b in self._buckets.values()]


class _MethodProxy:
    """Delegate attribute access to an OpenCV C++ object while timing selected methods."""

    def __init__(self, target, recorder: StageRecorder, methods: dict[str, str]):
        self._target = target
        self._recorder = recorder
        self._methods = methods

    def __getattr__(self, item: str):
        orig = getattr(self._target, item)
        label = self._methods.get(item)
        if label is None:
            return orig

        def wrapped(*args, **kwargs):
            # Inner OpenCV calls can run thousands of times; avoid spawning `ps` on macOS per call.
            sample_live = not (sys.platform == "darwin")
            return self._recorder._invoke(label, orig, args, kwargs, sample_live_rss=sample_live)

        return wrapped


def _mmvii_step_label(args) -> str:
    seq = list(args)
    if not seq:
        return "mmvii:probe"
    cmd = str(seq[0])
    if cmd == "OriBundleAdj" and len(seq) >= 4:
        return f"mmvii:OriBundleAdj:{seq[3]}"
    return f"mmvii:{cmd}"


def _install_hooks(script_name: str, mod, recorder: StageRecorder) -> None:
    """Attach sub-stage hooks cleanly without modifying production or check modules."""
    from mmvii_studio import dense, geodata, mmvii, ortho, tiepoints

    if script_name in ("check_aerial.py", "check_aerial_block.py"):
        if hasattr(mod, "prepare"):
            recorder.wrap(mod, "prepare", "prepare")
        if hasattr(mod, "inventory"):
            recorder.wrap(mod, "inventory", "inventory")
        if hasattr(mod, "evaluate"):
            orig_eval = mod.evaluate

            def wrapped_eval(root, ori, *args, **kwargs):
                return recorder.record_call(f"evaluate:{ori.name}", orig_eval, root, ori, *args, **kwargs)

            mod.evaluate = wrapped_eval
        if script_name == "check_aerial_block.py":
            from scripts import check_aerial as aerial_mod

            recorder.wrap(aerial_mod, "prepare", "prepare")

        recorder.wrap(tiepoints, "match_photos_opencv", "match_photos_opencv")
        recorder.wrap(tiepoints, "build_tracks_from_pairs", "track_build")
        recorder.wrap(tiepoints, "save_tiepoints", "save_tiepoints")
        recorder.wrap(tiepoints, "read_nixy", "read_nixy")

        orig_run_job = mmvii.run_job

        def wrapped_run_job(args, *pargs, **kwargs):
            return recorder.record_call(_mmvii_step_label(args), orig_run_job, args, *pargs, **kwargs)

        mmvii.run_job = wrapped_run_job

        try:
            import cv2  # type: ignore

            orig_sift = cv2.SIFT_create
            orig_bf = cv2.BFMatcher
            orig_fm = cv2.findFundamentalMat

            def wrapped_sift(*args, **kwargs):
                return _MethodProxy(orig_sift(*args, **kwargs), recorder, {"detectAndCompute": "sift_detect"})

            def wrapped_bf(*args, **kwargs):
                return _MethodProxy(orig_bf(*args, **kwargs), recorder, {"knnMatch": "pair_knn_match"})

            def wrapped_fm(*args, **kwargs):
                sample_live = not (sys.platform == "darwin")
                return recorder._invoke(
                    "pair_ransac", orig_fm, args, kwargs, sample_live_rss=sample_live
                )

            cv2.SIFT_create = wrapped_sift
            cv2.BFMatcher = wrapped_bf
            cv2.findFundamentalMat = wrapped_fm
        except ImportError:
            pass

    elif script_name == "check_aerial_products.py":
        sample_live_pair = not (sys.platform == "darwin")
        if hasattr(mod, "grid_orientation"):
            recorder.wrap(mod, "grid_orientation", "grid_orientation")
        if hasattr(mod, "stereo_pair"):
            recorder.wrap(mod, "stereo_pair", "stereo_pair", sample_live_rss=sample_live_pair)
        if hasattr(mod, "median_cells"):
            recorder.wrap(mod, "median_cells", "median_cells")
        if hasattr(mod, "verify"):
            recorder.wrap(mod, "verify", "verify")
        if hasattr(mod, "target_offset"):
            recorder.wrap(mod, "target_offset", "verify_target_offset")

        orig_write_ply = geodata.write_ply
        orig_read_ply = geodata.read_ply
        orig_write_tif = geodata.write_geotiff
        orig_read_tif = geodata.read_geotiff

        def wrapped_write_ply(*args, **kwargs):
            return recorder.record_call("ply_write", orig_write_ply, *args, **kwargs)

        def wrapped_read_ply(*args, **kwargs):
            label = "verify_ply_read" if recorder.current_parent() == "verify" else "ply_read"
            return recorder.record_call(label, orig_read_ply, *args, **kwargs)

        def wrapped_write_tif(*args, **kwargs):
            parent = recorder.current_parent()
            label = "ortho_write_geotiff" if parent == "orthorectify" else (
                "dem_write_geotiff" if parent == "build_dem" else "write_geotiff"
            )
            return recorder.record_call(label, orig_write_tif, *args, **kwargs)

        def wrapped_read_tif(*args, **kwargs):
            parent = recorder.current_parent()
            label = "verify_geotiff_read" if parent == "verify" else (
                "ortho_read_dem" if parent == "orthorectify" else "read_geotiff"
            )
            return recorder.record_call(label, orig_read_tif, *args, **kwargs)

        geodata.write_ply = wrapped_write_ply
        geodata.read_ply = wrapped_read_ply
        geodata.write_geotiff = wrapped_write_tif
        geodata.read_geotiff = wrapped_read_tif

        recorder.wrap(dense, "build_dem_from_cloud", "build_dem")
        recorder.wrap(ortho, "orthorectify_mmvii", "orthorectify")
        recorder.wrap(ortho, "seam_mismatch", "ortho_seam_mismatch")


def _dominant_peak_driver(sub_stages: list[dict]) -> dict | None:
    """Return the sub-stage with the largest exclusive (self) Python peak-RSS jump."""
    def _score(sub: dict) -> float:
        if "python_peak_self_delta_mib" in sub:
            return float(sub["python_peak_self_delta_mib"])
        return float(sub.get("python_peak_delta_mib", 0.0))

    candidates = [s for s in sub_stages if _score(s) > 0.0]
    if not candidates:
        return None
    return max(candidates, key=_score)


def _aggregate_runs(runs: list[dict]) -> dict:
    """Summarize repeated runs of one top-level stage with medians and min/max spread."""
    if len(runs) == 1:
        return dict(runs[0])
    out: dict[str, object] = {
        "exit_code": next((r["exit_code"] for r in runs if r["exit_code"]), 0),
        "repeats": len(runs),
        "seconds": round(statistics.median(r["seconds"] for r in runs), 3),
        "seconds_min": round(min(r["seconds"] for r in runs), 3),
        "seconds_max": round(max(r["seconds"] for r in runs), 3),
    }
    for key in ("python_peak_mib", "child_peak_mib"):
        vals = [r[key] for r in runs if key in r and r[key] is not None]
        if vals:
            out[key] = round(statistics.median(vals), 2)
            out[f"{key}_min"] = round(min(vals), 2)
            out[f"{key}_max"] = round(max(vals), 2)

    # Aggregate sub-stages by name in first-seen order
    order: list[str] = []
    by_name: dict[str, list[dict]] = {}
    for run in runs:
        for sub in run.get("sub_stages", ()):
            name = sub["name"]
            if name not in by_name:
                order.append(name)
                by_name[name] = []
            by_name[name].append(sub)

    agg_subs: list[dict] = []
    for name in order:
        items = by_name[name]
        entry: dict[str, object] = {
            "name": name,
            "calls": int(statistics.median(s["calls"] for s in items)),
            "seconds": round(statistics.median(s["seconds"] for s in items), 4),
            "seconds_min": round(min(s["seconds"] for s in items), 4),
            "seconds_max": round(max(s["seconds"] for s in items), 4),
        }
        if items[0].get("parent"):
            entry["parent"] = items[0]["parent"]
        for metric in (
            "rss_before_mib",
            "rss_after_mib",
            "rss_max_mib",
            "python_peak_before_mib",
            "python_peak_after_mib",
            "python_peak_delta_mib",
            "python_peak_self_delta_mib",
            "child_peak_after_mib",
            "child_peak_delta_mib",
        ):
            vals = [s[metric] for s in items if metric in s and s[metric] is not None]
            if vals:
                entry[metric] = round(statistics.median(vals), 2)
        agg_subs.append(entry)
    out["sub_stages"] = agg_subs
    driver = _dominant_peak_driver(agg_subs)
    if driver is not None:
        out["dominant_python_peak_stage"] = driver["name"]
    out["runs"] = runs
    return out


def format_stage_table(report: dict, machine: dict, repeats: int) -> str:
    """Render a citation-ready Markdown stage attribution report."""
    lines = [
        "# Aerial Stage Attribution Profile",
        "",
        f"- **Machine:** `{machine.get('platform', 'unknown')}` ({machine.get('cpu_count', '?')} CPUs"
        + (f", {machine['ram_gib']} GiB RAM" if "ram_gib" in machine else "")
        + f", Python {machine.get('python', '?')})",
        f"- **Repetitions:** {repeats}",
        "",
        "## Whole-stage summary",
        "",
        "| Stage | Wall (s) | Python peak (MiB) | Child peak (MiB) | Dominant Python peak stage | Exit |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for stage, data in report.items():
        wall = f"{data['seconds']:.3f}"
        if "seconds_min" in data and "seconds_max" in data:
            wall += f" ({data['seconds_min']:.3f}–{data['seconds_max']:.3f})"
        py_pk = f"{data['python_peak_mib']:.2f}" if "python_peak_mib" in data else "—"
        ch_pk = f"{data['child_peak_mib']:.2f}" if "child_peak_mib" in data else "—"
        dom = data.get("dominant_python_peak_stage") or "—"
        lines.append(f"| `{stage}` | {wall} | {py_pk} | {ch_pk} | `{dom}` | {data['exit_code']} |")

    for stage, data in report.items():
        subs = data.get("sub_stages") or []
        if not subs:
            continue
        lines.extend([
            "",
            f"## Sub-stages: `{stage}`",
            "",
            "| Sub-stage | Parent | Calls | Wall (s) | RSS before→after (MiB) | Self Py peak Δ (MiB) | Py peak after (MiB) | Child peak Δ (MiB) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for sub in subs:
            parent = f"`{sub['parent']}`" if sub.get("parent") else "—"
            rss_str = "—"
            if "rss_before_mib" in sub and "rss_after_mib" in sub:
                rss_str = f"{sub['rss_before_mib']:.1f} → {sub['rss_after_mib']:.1f}"
            self_d = sub.get("python_peak_self_delta_mib", sub.get("python_peak_delta_mib"))
            py_d = f"+{self_d:.2f}" if self_d is not None else "—"
            py_a = f"{sub['python_peak_after_mib']:.2f}" if "python_peak_after_mib" in sub else "—"
            ch_d = f"+{sub['child_peak_delta_mib']:.2f}" if "child_peak_delta_mib" in sub else "—"
            lines.append(
                f"| `{sub['name']}` | {parent} | {sub['calls']} | {sub['seconds']:.3f} "
                f"| {rss_str} | {py_d} | {py_a} | {ch_d} |"
            )
    lines.append("")
    return "\n".join(lines)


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
    parser.add_argument("--repeats", type=int, default=1, help="Number of repeated runs per stage (default: 1)")
    args = parser.parse_args()
    if args.link_images and not args.full_sparse:
        parser.error("--link-images requires --full-sparse")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    args.output.mkdir(parents=True)
    machine = _machine_info()
    stage_runs: dict[str, list[dict]] = {}
    report: dict[str, dict] = {}
    failed_code = 0

    for rep in range(1, args.repeats + 1):
        run_root = args.output if args.repeats == 1 else (args.output / f"run-{rep}")
        run_root.mkdir(parents=True, exist_ok=True)
        project = run_root / "project"
        products = run_root / "products"
        stages: dict[str, tuple] = {
            "sparse": ("check_aerial.py", args.data, project),
            "products": ("check_aerial_products.py", args.data, project, products),
        }
        if args.full_sparse:
            stages = {"full_sparse": ("check_aerial_block.py", args.data, "--reconstruct", project)}
            if args.link_images:
                stages["full_sparse"] += ("--link-images",)

        for stage, (script, *paths) in stages.items():
            metrics = run_root / (stage + ".json")
            entry = measure([sys.executable, __file__, "_stage", metrics, script, *paths])
            if metrics.exists():
                entry.update(json.loads(metrics.read_text(encoding="utf-8")))
            driver = _dominant_peak_driver(entry.get("sub_stages", []))
            if driver is not None:
                entry["dominant_python_peak_stage"] = driver["name"]
            stage_runs.setdefault(stage, []).append(entry)
            report[stage] = _aggregate_runs(stage_runs[stage])
            (args.output / "profile.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            summary = {"machine": machine, "repeats": args.repeats, "stages": report}
            (args.output / "profile_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            (args.output / "stage_table.md").write_text(
                format_stage_table(report, machine, args.repeats), encoding="utf-8"
            )
            if entry["exit_code"]:
                failed_code = entry["exit_code"]
                break
        if failed_code:
            break

    if failed_code:
        raise SystemExit(failed_code)


def run_stage():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    metrics = Path(sys.argv[2])
    script_name = sys.argv[3]
    script = Path(__file__).with_name(script_name)
    mod_name = f"scripts.{script.stem}"
    sys.argv = [str(script), *sys.argv[4:]]

    recorder = StageRecorder()
    try:
        mod = importlib.import_module(mod_name)
        _install_hooks(script_name, mod, recorder)
        mod.main()
    finally:
        payload: dict[str, object] = {}
        payload.update(_peak_rss_mib())
        rss = _current_rss_mib()
        if rss is not None:
            payload["python_rss_end_mib"] = rss
        payload["sub_stages"] = recorder.to_list()
        metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_stage"]:
        run_stage()
    else:
        main()
