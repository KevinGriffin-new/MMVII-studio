"""Repeatable timed benchmark and load-testing suite for MMVII Studio.

Measures wall-clock latency, throughput (items/s), and peak Python allocation
across the core local photogrammetry stages:
  1. ``quality``         — native image sharpness scoring (``quality.analyze_images``)
  2. ``track_build``     — Union-Find multi-view track assembly (``tiepoints.build_tracks_from_pairs``)
  3. ``nixy_io``         — NIXY tie-point write + read roundtrip (``tiepoints.write_nixy`` / ``read_nixy``)
  4. ``clean_tiepoints`` — multi-view triangulation + 4-criterion QC + filtering (``tiepoints.compute_tiepoint_metrics``)
  5. ``mmvii_ori_io``    — MMVII XML orientation write + read roundtrip (``mmvii_ori``)
  6. ``ortho_diff``      — differential orthorectification (``ortho.orthorectify_mmvii``)

Designed to run both locally (``small`` / ``medium`` / ``large`` load testing) and
inside GitHub Actions CI (``--preset ci --check-budgets --markdown-out ...``).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image

from . import lens as lensmod
from . import mmvii_ori
from . import ortho as orthomod
from . import quality as qualmod
from . import reflectance as reflmod
from . import tiepoints as tpmod


@dataclass(frozen=True)
class Preset:
    name: str
    quality_images: int
    quality_size: tuple[int, int]
    track_cams: int
    track_pairs_matches: int
    nixy_tracks: int
    clean_cams: int
    clean_tracks: int
    ori_poses: int
    ortho_cams: int
    ortho_img_size: tuple[int, int]
    ortho_grid: int
    refl_frames: int
    refl_size: tuple[int, int]
    # Generous wall-clock CI budgets (seconds). Tuned to catch algorithmic regressions
    # (e.g. accidental O(N^2) or unvectorized loops) without flaking on shared runners.
    budgets_s: dict[str, float]


PRESETS: dict[str, Preset] = {
    "small": Preset(
        name="small",
        quality_images=8,
        quality_size=(640, 480),
        track_cams=16,
        track_pairs_matches=4_000,
        nixy_tracks=3_000,
        clean_cams=12,
        clean_tracks=5_000,
        ori_poses=30,
        ortho_cams=4,
        ortho_img_size=(320, 240),
        ortho_grid=200,
        refl_frames=4,
        refl_size=(640, 480),
        budgets_s={
            "quality": 5.0,
            "track_build": 2.0,
            "nixy_io": 2.0,
            "clean_tiepoints": 3.0,
            "mmvii_ori_io": 2.0,
            "ortho_diff": 4.0,
            "reflectance": 2.0,
        },
    ),
    "ci": Preset(
        name="ci",
        quality_images=24,
        quality_size=(1024, 768),
        track_cams=40,
        track_pairs_matches=20_000,
        nixy_tracks=15_000,
        clean_cams=25,
        clean_tracks=25_000,
        ori_poses=100,
        ortho_cams=6,
        ortho_img_size=(400, 300),
        ortho_grid=400,
        refl_frames=12,
        refl_size=(1280, 960),
        budgets_s={
            "quality": 8.0,
            "track_build": 4.0,
            "nixy_io": 4.0,
            "clean_tiepoints": 5.0,
            "mmvii_ori_io": 4.0,
            "ortho_diff": 8.0,
            "reflectance": 4.0,
        },
    ),
    "medium": Preset(
        name="medium",
        quality_images=100,
        quality_size=(1280, 960),
        track_cams=100,
        track_pairs_matches=100_000,
        nixy_tracks=100_000,
        clean_cams=50,
        clean_tracks=100_000,
        ori_poses=300,
        ortho_cams=9,
        ortho_img_size=(600, 450),
        ortho_grid=800,
        refl_frames=40,
        refl_size=(1280, 960),
        budgets_s={
            "quality": 25.0,
            "track_build": 15.0,
            "nixy_io": 15.0,
            "clean_tiepoints": 12.0,
            "mmvii_ori_io": 10.0,
            "ortho_diff": 20.0,
            "reflectance": 10.0,
        },
    ),
    "large": Preset(
        name="large",
        quality_images=300,
        quality_size=(1600, 1200),
        track_cams=250,
        track_pairs_matches=500_000,
        nixy_tracks=300_000,
        clean_cams=100,
        clean_tracks=500_000,
        ori_poses=1_000,
        ortho_cams=16,
        ortho_img_size=(800, 600),
        ortho_grid=1500,
        refl_frames=120,
        refl_size=(1600, 1200),
        budgets_s={
            "quality": 90.0,
            "track_build": 60.0,
            "nixy_io": 60.0,
            "clean_tiepoints": 45.0,
            "mmvii_ori_io": 30.0,
            "ortho_diff": 60.0,
            "reflectance": 30.0,
        },
    ),
}

ALL_CASES: tuple[str, ...] = (
    "quality",
    "track_build",
    "nixy_io",
    "clean_tiepoints",
    "mmvii_ori_io",
    "ortho_diff",
    "reflectance",
)


@dataclass(frozen=True)
class BenchResult:
    name: str
    workload: str
    items: float
    unit: str
    elapsed_s: float
    throughput: float
    peak_alloc_mb: float
    budget_s: float | None
    passed_budget: bool
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _rss_mb() -> float:
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports KiB
        return (r / (1024.0 * 1024.0)) if sys.platform == "darwin" else (r / 1024.0)
    except Exception:
        return 0.0


def _measure(
    name: str,
    workload: str,
    items: float,
    unit: str,
    budget_s: float | None,
    fn: Callable[[], str],
    *,
    trace_memory: bool = False,
) -> BenchResult:
    gc.collect()
    if trace_memory:
        tracemalloc.start()
    t0 = time.perf_counter()
    detail = fn() or ""
    elapsed = time.perf_counter() - t0
    if trace_memory:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        mem_mb = peak_bytes / (1024.0 * 1024.0)
    else:
        mem_mb = _rss_mb()
    thr = (items / elapsed) if elapsed > 0 else float("inf")
    passed = True if budget_s is None else (elapsed <= budget_s)
    return BenchResult(
        name=name,
        workload=workload,
        items=items,
        unit=unit,
        elapsed_s=round(elapsed, 4),
        throughput=round(thr, 1),
        peak_alloc_mb=round(mem_mb, 1),
        budget_s=budget_s,
        passed_budget=passed,
        detail=detail,
    )


def _make_nadir_grid_ori(root: Path, n_cams: int, w: int = 1000, h: int = 800,
                         f: float = 800.0) -> mmvii_ori.MMVIIOrientation:
    rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    cal = lensmod.Calibration("MMVII", width=w, height=h, f=f, k1=-0.015, k2=0.002, p1=0.0003)
    cols = max(2, int(round(n_cams ** 0.5)))
    poses: list[mmvii_ori.MMVIICameraPose] = []
    for k in range(n_cams):
        r, c = divmod(k, cols)
        x = 500_000.0 + c * 15.0
        y = 5_455_000.0 - r * 15.0
        z = 50.0 + 0.3 * (k % 3)
        poses.append(mmvii_ori.MMVIICameraPose(f"IMG_{k:04d}.jpg", "Cal1", (x, y, z), rot))
    return mmvii_ori.MMVIIOrientation(
        name="BenchOri",
        folder=root / "MMVII-PhgrProj" / "Ori" / "BenchOri",
        poses=poses,
        calibrations={"Cal1": cal},
    )


# ---------------- Individual benchmark cases ----------------

def _bench_quality(preset: Preset, work: Path) -> BenchResult:
    w, h = preset.quality_size
    rng = np.random.default_rng(101)
    # Build one reusable textured array and vary slightly per image on disk (setup outside timer)
    yy, xx = np.mgrid[0:h, 0:w]
    base = (((xx // 8 + yy // 8) % 2) * 160 + rng.integers(0, 60, size=(h, w))).astype(np.uint8)
    rgb = np.stack([base, np.roll(base, 3, axis=1), np.roll(base, 5, axis=0)], axis=-1)
    img_dir = work / "quality"
    img_dir.mkdir(parents=True, exist_ok=True)
    rel_paths: list[str] = []
    pil = Image.fromarray(rgb, "RGB")
    for i in range(preset.quality_images):
        p = img_dir / f"Q_{i:04d}.jpg"
        pil.save(p, quality=90)
        rel_paths.append(f"Q_{i:04d}.jpg")

    def run() -> str:
        res, errs = qualmod.analyze_images(img_dir, rel_paths)
        if errs or len(res) != len(rel_paths):
            raise RuntimeError(f"quality bench errors: {errs[:3]}")
        return f"median={float(np.median([r.score for r in res.values()])):.3f}"

    return _measure(
        "quality",
        f"{preset.quality_images} imgs ({w}x{h})",
        preset.quality_images,
        "img",
        preset.budgets_s.get("quality"),
        run,
    )


def _bench_track_build(preset: Preset, _work: Path) -> BenchResult:
    n_cams = preset.track_cams
    n_matches = preset.track_pairs_matches
    # Build synthetic sequential overlap matches (cam i <-> cam i+1 and i+2) forming 3-view tracks
    tracks_per_cam = max(10, n_matches // max(1, (n_cams - 1) * 2))
    keypoints: dict[str, list[tuple[float, float]]] = {}
    for c in range(n_cams):
        keypoints[f"IMG_{c:04d}.jpg"] = [(float(k % 1000), float((k * 7) % 800)) for k in range(tracks_per_cam * 2)]

    pairs: list[tuple[str, str, list[tuple[int, int]]]] = []
    total_edges = 0
    for c in range(n_cams - 1):
        m1 = [(k, k) for k in range(tracks_per_cam)]
        pairs.append((f"IMG_{c:04d}.jpg", f"IMG_{c + 1:04d}.jpg", m1))
        total_edges += len(m1)
        if c + 2 < n_cams:
            m2 = [(k, k) for k in range(tracks_per_cam // 2)]
            pairs.append((f"IMG_{c:04d}.jpg", f"IMG_{c + 2:04d}.jpg", m2))
            total_edges += len(m2)

    def run() -> str:
        tracks = tpmod.build_tracks_from_pairs(pairs, keypoints)
        return f"{len(tracks)} tracks"

    return _measure(
        "track_build",
        f"{total_edges:,} pair matches ({n_cams} cams)",
        total_edges,
        "match",
        preset.budgets_s.get("track_build"),
        run,
    )


def _bench_nixy_io(preset: Preset, work: Path) -> BenchResult:
    n_tracks = preset.nixy_tracks
    tracks = [
        tpmod.TiePointTrack(
            tid,
            [
                (f"IMG_{(tid % 20):04d}.jpg", 100.0 + (tid % 800), 100.0 + ((tid * 3) % 600)),
                (f"IMG_{((tid + 1) % 20):04d}.jpg", 120.0 + (tid % 800), 105.0 + ((tid * 3) % 600)),
                (f"IMG_{((tid + 2) % 20):04d}.jpg", 140.0 + (tid % 800), 110.0 + ((tid * 3) % 600)),
            ],
        )
        for tid in range(1, n_tracks + 1)
    ]
    n_obs = n_tracks * 3
    dest = work / "nixy" / "tracks.nixy"

    def run() -> str:
        tpmod.write_nixy(tracks, dest)
        got = tpmod.read_nixy(dest, name="bench")
        if len(got.tracks) != n_tracks:
            raise RuntimeError(f"Expected {n_tracks} tracks, got {len(got.tracks)}")
        return f"{n_obs:,} obs"

    return _measure(
        "nixy_io",
        f"{n_tracks:,} tracks ({n_obs:,} obs) W+R",
        n_obs,
        "obs",
        preset.budgets_s.get("nixy_io"),
        run,
    )


def _bench_clean_tiepoints(preset: Preset, work: Path) -> BenchResult:
    ori = _make_nadir_grid_ori(work, preset.clean_cams)
    cal = ori.calibrations["Cal1"]
    rng = np.random.default_rng(202)
    n_tracks = preset.clean_tracks

    # Generate realistic 3-view tracks projected from 3D points across camera triplets
    n_poses = len(ori.poses)
    triplets = [(i, (i + 1) % n_poses, (i + 2) % n_poses) for i in range(n_poses - 2)]
    # Precompute 3D ground points around each triplet's centroid in vectorized batches
    per_trip = max(1, (n_tracks + len(triplets) - 1) // len(triplets))
    tracks: list[tpmod.TiePointTrack] = []
    tid = 1
    for i0, i1, i2 in triplets:
        k = min(per_trip, n_tracks - len(tracks))
        if k <= 0:
            break
        p0, p1, p2 = ori.poses[i0], ori.poses[i1], ori.poses[i2]
        cx = (p0.center[0] + p1.center[0] + p2.center[0]) / 3.0
        cy = (p0.center[1] + p1.center[1] + p2.center[1]) / 3.0
        pts = np.column_stack([
            cx + rng.uniform(-12.0, 12.0, size=k),
            cy + rng.uniform(-10.0, 10.0, size=k),
            rng.uniform(-2.0, 2.0, size=k),
        ])
        u0, v0 = mmvii_ori.project_world_points(p0, cal, pts)
        u1, v1 = mmvii_ori.project_world_points(p1, cal, pts)
        u2, v2 = mmvii_ori.project_world_points(p2, cal, pts)
        # Add realistic subpixel noise + 5% outliers
        noise = rng.normal(0.0, 0.25, size=(k, 6))
        outliers = rng.random(k) < 0.05
        noise[outliers, 4] += 5.0
        for j in range(k):
            tracks.append(tpmod.TiePointTrack(tid, [
                (p0.image, float(u0[j] + noise[j, 0]), float(v0[j] + noise[j, 1])),
                (p1.image, float(u1[j] + noise[j, 2]), float(v1[j] + noise[j, 3])),
                (p2.image, float(u2[j] + noise[j, 4]), float(v2[j] + noise[j, 5])),
            ]))
            tid += 1
    tp_set = tpmod.TiePointSet("BenchTP", tracks=tracks, provider="bench")

    def run() -> str:
        metrics = tpmod.compute_tiepoint_metrics(tp_set, ori)
        cleaned, summary = tpmod.filter_tiepoints(
            tp_set, metrics,
            max_reprojection_error_px=1.5,
            max_reconstruction_uncertainty=30.0,
            min_image_count=3,
        )
        return f"kept {summary.kept:,}/{summary.total_before:,}"

    return _measure(
        "clean_tiepoints",
        f"{len(tracks):,} tracks × {n_poses} cams",
        len(tracks),
        "track",
        preset.budgets_s.get("clean_tiepoints"),
        run,
    )


def _bench_mmvii_ori_io(preset: Preset, work: Path) -> BenchResult:
    ori = _make_nadir_grid_ori(work / "ori_io", preset.ori_poses)
    folder = ori.folder

    def run() -> str:
        mmvii_ori.write_orientation(folder, ori)
        got = mmvii_ori.read_orientation(folder)
        if len(got.poses) != len(ori.poses):
            raise RuntimeError(f"Expected {len(ori.poses)} poses, got {len(got.poses)}")
        return f"{len(got.poses)} poses"

    return _measure(
        "mmvii_ori_io",
        f"{preset.ori_poses} poses XML W+R",
        preset.ori_poses,
        "pose",
        preset.budgets_s.get("mmvii_ori_io"),
        run,
    )


def _bench_ortho_diff(preset: Preset, work: Path) -> BenchResult:
    from pyproj import CRS

    root = work / "ortho"
    root.mkdir(parents=True, exist_ok=True)
    w, h = preset.ortho_img_size
    ori = _make_nadir_grid_ori(root, preset.ortho_cams, w=w, h=h, f=float(w) * 0.85)
    mmvii_ori.write_orientation(ori.folder, ori)
    rng = np.random.default_rng(303)
    tex = rng.integers(40, 220, size=(h, w, 3), dtype=np.uint8)
    img = Image.fromarray(tex, "RGB")
    for p in ori.poses:
        img.save(root / p.image, quality=85)

    # Footprint span around camera centers -> choose resolution for ~ortho_grid x ortho_grid output
    xs = [p.center[0] for p in ori.poses]
    ys = [p.center[1] for p in ori.poses]
    span = max(max(xs) - min(xs) + 45.0, max(ys) - min(ys) + 45.0)
    gsd = span / float(preset.ortho_grid)
    crs = CRS.from_epsg(32610)
    settings = orthomod.OrthoSettings(
        dem=None,
        dem_label="bench",
        height=0.0,
        resolution=gsd,
        resampling=orthomod.RESAMPLING[1],  # Bilinear
    )

    def run() -> str:
        res = orthomod.orthorectify_mmvii(ori.folder, root, crs, settings=settings)
        info = res.info.get("orthos", {}).get("bench") or {}
        ow, oh = info.get("width", preset.ortho_grid), info.get("height", preset.ortho_grid)
        mpx = (ow * oh) / 1e6
        return f"{ow}x{oh} ({mpx:.2f} Mpx)"

    mpx_est = (preset.ortho_grid * preset.ortho_grid) / 1e6
    return _measure(
        "ortho_diff",
        f"{preset.ortho_cams} cams -> ~{preset.ortho_grid}x{preset.ortho_grid} ortho",
        mpx_est,
        "Mpx",
        preset.budgets_s.get("ortho_diff"),
        run,
    )


def _bench_reflectance(preset: Preset, _work: Path) -> BenchResult:
    w, h = preset.refl_size
    rng = np.random.default_rng(404)
    raw_nir = rng.integers(8000, 48000, size=(h, w), dtype=np.uint16)
    raw_red = rng.integers(5000, 30000, size=(h, w), dtype=np.uint16)
    meta_nir = reflmod.RadiometryMeta(
        path="nir.tif", width=w, height=h, band="NIR", wavelength_nm=840.0,
        bit_depth=16, black_level=4800.0, vignette_center=(w * 0.5, h * 0.5),
        vignette_poly=(-2.5e-4, 3.0e-7, -1.0e-10), rad_a1=0.002, rad_a2=1e-7, rad_a3=1e-6,
        exposure_s=0.001, gain=2.0, irradiance=0.85,
    )
    meta_red = reflmod.RadiometryMeta(
        path="red.tif", width=w, height=h, band="Red", wavelength_nm=668.0,
        bit_depth=16, black_level=4800.0, vignette_center=(w * 0.5, h * 0.5),
        vignette_poly=(-2.2e-4, 2.5e-7, -8.0e-11), rad_a1=0.0018, rad_a2=1e-7, rad_a3=1e-6,
        exposure_s=0.001, gain=2.0, irradiance=0.92,
    )
    cal_nir = reflmod.PanelCalibration("NIR", "panel.tif", 0.49, 0.5, 0.98, 0.80, (0, 0, 10, 10))
    cal_red = reflmod.PanelCalibration("Red", "panel.tif", 0.49, 0.5, 0.98, 0.90, (0, 0, 10, 10))
    n_frames = preset.refl_frames

    def run() -> str:
        vig_n = reflmod.vignette_map(h, w, meta_nir.vignette_center, meta_nir.vignette_poly)
        vig_r = reflmod.vignette_map(h, w, meta_red.vignette_center, meta_red.vignette_poly)
        last_med = 0.0
        for _ in range(n_frames):
            rn = reflmod.radiance_to_reflectance(
                reflmod.raw_to_radiance(raw_nir, meta_nir, vig=vig_n),
                cal_nir, img_irradiance=meta_nir.irradiance,
            )
            rr = reflmod.radiance_to_reflectance(
                reflmod.raw_to_radiance(raw_red, meta_red, vig=vig_r),
                cal_red, img_irradiance=meta_red.irradiance,
            )
            ndvi = reflmod.evaluate_band_math(reflmod.INDEX_PRESETS["NDVI"], {"NIR": rn, "Red": rr})
            last_med = float(np.nanmedian(ndvi))
        return f"median NDVI={last_med:.3f}"

    mpx = (n_frames * w * h * 2) / 1e6
    return _measure(
        "reflectance",
        f"{n_frames} dual-band frames ({w}x{h}) + NDVI",
        mpx,
        "Mpx",
        preset.budgets_s.get("reflectance"),
        run,
    )


_RUNNERS: dict[str, Callable[[Preset, Path], BenchResult]] = {
    "quality": _bench_quality,
    "track_build": _bench_track_build,
    "nixy_io": _bench_nixy_io,
    "clean_tiepoints": _bench_clean_tiepoints,
    "mmvii_ori_io": _bench_mmvii_ori_io,
    "ortho_diff": _bench_ortho_diff,
    "reflectance": _bench_reflectance,
}


def run_suite(
    preset_name: str = "ci",
    cases: Sequence[str] | None = None,
) -> dict:
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; expected one of {tuple(PRESETS)}")
    preset = PRESETS[preset_name]
    selected = list(ALL_CASES if not cases else cases)
    for c in selected:
        if c not in _RUNNERS:
            raise ValueError(f"Unknown benchmark case {c!r}; expected one of {ALL_CASES}")

    results: list[BenchResult] = []
    t_all = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"mmvii-bench-{preset_name}-") as td:
        work = Path(td)
        for name in selected:
            results.append(_RUNNERS[name](preset, work))
    total_s = round(time.perf_counter() - t_all, 4)

    git_sha = ""
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass

    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "preset": preset_name,
        "git_sha": git_sha,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu_count": os.cpu_count() or 1,
        "total_elapsed_s": total_s,
        "all_budgets_passed": all(r.passed_budget for r in results),
        "results": [r.to_dict() for r in results],
    }


def format_markdown(report: dict, baseline: dict | None = None) -> str:
    base_map = {r["name"]: r for r in (baseline.get("results", []) if baseline else [])}
    lines = [
        f"### MMVII Studio Performance Benchmark (`{report['preset']}`)",
        "",
        f"- **Host:** `{report['platform']}` ({report['cpu_count']} CPUs) | "
        f"Python `{report['python']}` | NumPy `{report['numpy']}`"
        + (f" | Commit `{report['git_sha']}`" if report.get("git_sha") else ""),
        f"- **Total suite time:** `{report['total_elapsed_s']:.2f} s` | "
        f"**Budgets:** {'PASS' if report['all_budgets_passed'] else 'FAIL'}",
        "",
    ]
    if base_map:
        lines.append("| Benchmark | Workload | Time (s) | vs Baseline | Throughput | Peak Mem (MB) | Budget (s) | Status |")
        lines.append("|---|---|---:|---:|---:|---:|---:|:---:|")
    else:
        lines.append("| Benchmark | Workload | Time (s) | Throughput | Peak Mem (MB) | Budget (s) | Status |")
        lines.append("|---|---|---:|---:|---:|---:|:---:|")

    for r in report["results"]:
        thr_str = f"{r['throughput']:,.1f} {r['unit']}/s"
        bud_str = f"{r['budget_s']:.1f}" if r["budget_s"] is not None else "—"
        status = "PASS" if r["passed_budget"] else "**FAIL**"
        if base_map:
            b = base_map.get(r["name"])
            if b and b["elapsed_s"] > 0:
                delta_pct = 100.0 * (r["elapsed_s"] - b["elapsed_s"]) / b["elapsed_s"]
                speedup = b["elapsed_s"] / max(r["elapsed_s"], 1e-6)
                cmp_str = f"{delta_pct:+.1f}% ({speedup:.2f}×)"
            else:
                cmp_str = "—"
            lines.append(
                f"| `{r['name']}` | {r['workload']} | {r['elapsed_s']:.3f} | {cmp_str} | "
                f"{thr_str} | {r['peak_alloc_mb']:.1f} | {bud_str} | {status} |"
            )
        else:
            lines.append(
                f"| `{r['name']}` | {r['workload']} | {r['elapsed_s']:.3f} | "
                f"{thr_str} | {r['peak_alloc_mb']:.1f} | {bud_str} | {status} |"
            )
    lines.append("")
    return "\n".join(lines)


def check_regressions(report: dict, baseline: dict, max_regression_pct: float) -> list[str]:
    """Return human-readable failure messages for any case slower than baseline by > max_regression_pct."""
    base_map = {r["name"]: r for r in baseline.get("results", [])}
    failures: list[str] = []
    for r in report["results"]:
        b = base_map.get(r["name"])
        if not b or b["elapsed_s"] <= 0:
            continue
        pct = 100.0 * (r["elapsed_s"] - b["elapsed_s"]) / b["elapsed_s"]
        if pct > max_regression_pct:
            failures.append(
                f"{r['name']}: {r['elapsed_s']:.3f}s vs baseline {b['elapsed_s']:.3f}s ({pct:+.1f}% > +{max_regression_pct:.1f}%)"
            )
    return failures


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Timed benchmark & load-testing harness for MMVII Studio.")
    ap.add_argument("--preset", choices=tuple(PRESETS), default="ci",
                    help="Workload scale preset (default: ci)")
    ap.add_argument("--only", default="",
                    help=f"Comma-separated subset of cases ({','.join(ALL_CASES)})")
    ap.add_argument("--json-out", type=Path, help="Write structured JSON report to this path")
    ap.add_argument("--markdown-out", type=Path, help="Write Markdown table report to this path")
    ap.add_argument("--compare", type=Path, help="Compare against a previous JSON benchmark report")
    ap.add_argument("--check-budgets", action="store_true",
                    help="Exit non-zero if any benchmark exceeds its preset budget")
    ap.add_argument("--max-regression-pct", type=float, default=None,
                    help="With --compare, exit non-zero if any benchmark regresses by more than this %%")
    args = ap.parse_args(argv)

    cases = [c.strip() for c in args.only.split(",") if c.strip()] or None
    report = run_suite(args.preset, cases)
    baseline = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare and args.compare.is_file() else None
    md = format_markdown(report, baseline)
    print(md)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md + "\n", encoding="utf-8")

    failed = False
    if args.check_budgets and not report["all_budgets_passed"]:
        bad = [r["name"] for r in report["results"] if not r["passed_budget"]]
        print(f"BUDGET FAILURE: exceeded budget in {', '.join(bad)}", file=sys.stderr)
        failed = True
    if baseline and args.max_regression_pct is not None:
        regs = check_regressions(report, baseline, args.max_regression_pct)
        if regs:
            print("REGRESSION FAILURE:\n  " + "\n  ".join(regs), file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
