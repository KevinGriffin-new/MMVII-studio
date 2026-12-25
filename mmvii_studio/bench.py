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

from . import dense as densemod
from . import geodata
from . import lens as lensmod
from . import lidar as lidarmod
from . import masks as masksmod
from . import mesh as meshmod
from . import mmvii_ori
from . import ortho as orthomod
from . import quality as qualmod
from . import reflectance as reflmod
from . import rig as rigmod
from . import shapes as shapesmod
from . import tiepoints as tpmod
from .exif import ImageInfo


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
    ground_pts: int
    ground_grid_span: float
    dem_pts: int
    dem_res: float
    vol_dem_size: int
    ms_captures: int
    ms_img_size: tuple[int, int]
    ms_ortho_grid: int
    mask_images: int
    mask_size: tuple[int, int]
    mesh_dem_size: int
    lidar_icp_pts: int
    lidar_voxel_pts: int
    # Generous wall-clock CI budgets (seconds). Tuned to catch algorithmic regressions
    # (e.g. accidental O(N^2) or unvectorized loops) without flaking on shared runners.
    budgets_s: dict[str, float]
    sift_images: int = 12
    sift_size: tuple[int, int] = (1280, 960)
    sift_keypoints: int = 3500
    default_cases: tuple[str, ...] | None = None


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
        ground_pts=40_000,
        ground_grid_span=100.0,
        dem_pts=30_000,
        dem_res=1.0,
        vol_dem_size=256,
        ms_captures=4,
        ms_img_size=(160, 160),
        ms_ortho_grid=160,
        mask_images=4,
        mask_size=(480, 360),
        mesh_dem_size=128,
        lidar_icp_pts=800,
        lidar_voxel_pts=40_000,
        budgets_s={
            "quality": 5.0,
            "track_build": 2.0,
            "nixy_io": 2.0,
            "clean_tiepoints": 3.0,
            "mmvii_ori_io": 2.0,
            "ortho_diff": 4.0,
            "reflectance": 2.0,
            "ground_class": 3.0,
            "dem_contours": 3.0,
            "stockpile_vol": 2.0,
            "ms_ortho": 5.0,
            "masks": 3.0,
            "mesh_obj": 3.0,
            "lidar_icp": 3.0,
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
        ground_pts=250_000,
        ground_grid_span=250.0,
        dem_pts=120_000,
        dem_res=0.5,
        vol_dem_size=512,
        ms_captures=4,
        ms_img_size=(240, 240),
        ms_ortho_grid=300,
        mask_images=8,
        mask_size=(1024, 768),
        mesh_dem_size=256,
        lidar_icp_pts=2_000,
        lidar_voxel_pts=150_000,
        budgets_s={
            "quality": 8.0,
            "track_build": 4.0,
            "nixy_io": 4.0,
            "clean_tiepoints": 5.0,
            "mmvii_ori_io": 4.0,
            "ortho_diff": 8.0,
            "reflectance": 4.0,
            "ground_class": 6.0,
            "dem_contours": 6.0,
            "stockpile_vol": 4.0,
            "ms_ortho": 8.0,
            "masks": 5.0,
            "mesh_obj": 5.0,
            "lidar_icp": 4.0,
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
        ground_pts=1_000_000,
        ground_grid_span=500.0,
        dem_pts=400_000,
        dem_res=0.5,
        vol_dem_size=1024,
        ms_captures=9,
        ms_img_size=(400, 400),
        ms_ortho_grid=600,
        mask_images=15,
        mask_size=(1600, 1200),
        mesh_dem_size=512,
        lidar_icp_pts=4_000,
        lidar_voxel_pts=500_000,
        budgets_s={
            "quality": 25.0,
            "track_build": 15.0,
            "nixy_io": 15.0,
            "clean_tiepoints": 12.0,
            "mmvii_ori_io": 10.0,
            "ortho_diff": 20.0,
            "reflectance": 10.0,
            "ground_class": 15.0,
            "dem_contours": 15.0,
            "stockpile_vol": 10.0,
            "ms_ortho": 25.0,
            "masks": 15.0,
            "mesh_obj": 12.0,
            "lidar_icp": 10.0,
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
        ground_pts=4_000_000,
        ground_grid_span=800.0,
        dem_pts=1_500_000,
        dem_res=0.5,
        vol_dem_size=2048,
        ms_captures=16,
        ms_img_size=(640, 480),
        ms_ortho_grid=1000,
        mask_images=40,
        mask_size=(2048, 1536),
        mesh_dem_size=1024,
        lidar_icp_pts=8_000,
        lidar_voxel_pts=1_500_000,
        budgets_s={
            "quality": 90.0,
            "track_build": 60.0,
            "nixy_io": 60.0,
            "clean_tiepoints": 45.0,
            "mmvii_ori_io": 30.0,
            "ortho_diff": 60.0,
            "reflectance": 30.0,
            "ground_class": 45.0,
            "dem_contours": 45.0,
            "stockpile_vol": 30.0,
            "ms_ortho": 75.0,
            "masks": 45.0,
            "mesh_obj": 40.0,
            "lidar_icp": 25.0,
        },
    ),
    "matching": Preset(
        name="matching",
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
        ground_pts=40_000,
        ground_grid_span=100.0,
        dem_pts=30_000,
        dem_res=1.0,
        vol_dem_size=256,
        ms_captures=4,
        ms_img_size=(160, 160),
        ms_ortho_grid=160,
        mask_images=4,
        mask_size=(480, 360),
        mesh_dem_size=128,
        lidar_icp_pts=800,
        lidar_voxel_pts=40_000,
        budgets_s={"sift_match": 30.0},
        sift_images=16,
        sift_size=(1600, 1200),
        sift_keypoints=3500,
        default_cases=("sift_match",),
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
    "ground_class",
    "dem_contours",
    "stockpile_vol",
    "ms_ortho",
    "masks",
    "mesh_obj",
    "lidar_icp",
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


def _bench_ground_class(preset: Preset, _work: Path) -> BenchResult:
    rng = np.random.default_rng(505)
    n = preset.ground_pts
    span = preset.ground_grid_span
    x = rng.uniform(0.0, span, size=n)
    y = rng.uniform(0.0, span, size=n)
    z = 100.0 + 0.03 * x + 0.02 * y + rng.normal(0.0, 0.08, size=n)
    # Two synthetic buildings + a cluster of trees above ground
    b1 = (x > span * 0.2) & (x < span * 0.35) & (y > span * 0.25) & (y < span * 0.42)
    b2 = (x > span * 0.6) & (x < span * 0.72) & (y > span * 0.55) & (y < span * 0.70)
    z = np.where(b1, z + 10.0, np.where(b2, z + 7.5, z))
    xyz = np.column_stack([x, y, z])
    cfg = densemod.GroundClassConfig(cell_size_m=32.0, grid_step_m=1.0, max_distance_m=1.0)

    def run() -> str:
        cls = densemod.classify_ground_numpy(xyz, cfg)
        ng = int(np.sum(cls == densemod.ASPRS_GROUND))
        return f"ground={ng:,}/{n:,}"

    return _measure(
        "ground_class",
        f"{n:,} pts ({int(span)}x{int(span)}m PMF)",
        n / 1e3,
        "kpt",
        preset.budgets_s.get("ground_class"),
        run,
    )


def _bench_dem_contours(preset: Preset, work: Path) -> BenchResult:
    from pyproj import CRS

    rng = np.random.default_rng(606)
    n = preset.dem_pts
    span = 120.0
    x = 500_000.0 + rng.uniform(0.0, span, size=n)
    y = 5_455_000.0 + rng.uniform(0.0, span, size=n)
    z = (
        100.0
        + 6.0 * np.sin((x - 500_000.0) * 0.06) * np.cos((y - 5_455_000.0) * 0.06)
        + 0.04 * (x - 500_000.0)
    )
    ply_path = densemod.write_ply(work / "dem_cloud.ply", np.column_stack([x, y, z]))
    out_dir = work / "dem_out"
    cnt_path = out_dir / "contours.geojson"
    crs = CRS.from_epsg(32610)
    dcfg = densemod.DemConfig(label="DSM", resolution=preset.dem_res, aggregation="max", interpolate=True)
    ccfg = densemod.ContourConfig(interval=1.0)

    def run() -> str:
        res = densemod.build_dem_from_cloud(ply_path, out_dir, crs, dcfg)
        tif = res.get("DSM").path(res.out_dir, "tif")
        cres = densemod.generate_contours(tif, cnt_path, ccfg, provider="native")
        return f"{cres['feature_count']} contours"

    return _measure(
        "dem_contours",
        f"{n:,} pts -> {preset.dem_res}m DSM + contours",
        n / 1e3,
        "kpt",
        preset.budgets_s.get("dem_contours"),
        run,
    )


def _bench_stockpile_vol(preset: Preset, work: Path) -> BenchResult:
    sz = preset.vol_dem_size
    x0, y0 = 500_000.0, 5_455_000.0
    gsd = 0.25
    xs = x0 + (np.arange(sz) + 0.5) * gsd
    ys = y0 + (sz - np.arange(sz) - 0.5) * gsd
    gx, gy = np.meshgrid(xs, ys)
    cx, cy = x0 + sz * gsd * 0.5, y0 + sz * gsd * 0.5
    rad = sz * gsd * 0.28
    dist = np.hypot(gx - cx, gy - cy)
    dem_arr = (100.0 + 0.02 * (gx - x0) + np.maximum(0.0, 6.0 * (1.0 - dist / rad))).astype(np.float32)
    dem_tif = work / "vol_dsm.tif"
    geodata.write_geotiff(dem_tif, dem_arr, (x0, x0 + sz * gsd, y0, y0 + sz * gsd), 32610)

    pad = rad * 1.15
    poly = [(cx - pad, cy - pad), (cx + pad, cy - pad), (cx + pad, cy + pad), (cx - pad, cy + pad)]
    line = [(cx - pad, cy), (cx + pad, cy)]

    def run() -> str:
        vol = shapesmod.compute_stockpile_volume(dem_tif, poly, base_mode="best_fit_plane")
        prof = shapesmod.sample_elevation_profile(dem_tif, line, n_samples=250)
        return f"cut={vol.cut_volume:.1f} m3, len={prof.length_3d:.1f} m"

    mpx = (sz * sz) / 1e6
    return _measure(
        "stockpile_vol",
        f"{sz}x{sz} DEM volume + profile",
        mpx,
        "Mpx",
        preset.budgets_s.get("stockpile_vol"),
        run,
    )


def _bench_ms_ortho(preset: Preset, work: Path) -> BenchResult:
    from pyproj import CRS

    root = work / "ms_ortho"
    root.mkdir(parents=True, exist_ok=True)
    w, h = preset.ms_img_size
    n_caps = preset.ms_captures
    cols = max(2, int(round(n_caps ** 0.5)))
    x0, y0, z0 = 500_000.0, 5_455_000.0, 100.0
    cal = lensmod.Calibration("MSCam", width=w, height=h, f=float(w) * 0.9, k1=-0.015)
    R_nadir = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    band_defs = [
        ("Blue", 1, 0.08, 0.20, (0.0, 0.0, 0.0)),
        ("Green", 2, 0.16, 0.24, (0.03, 0.0, 0.0)),
        ("Red", 3, 0.07, 0.28, (-0.03, 0.02, 0.0)),
        ("RedEdge", 5, 0.30, 0.26, (0.02, -0.02, 0.0)),
        ("NIR", 4, 0.62, 0.27, (-0.02, -0.02, 0.0)),
    ]
    rng = np.random.default_rng(707)
    base_tex = rng.uniform(0.92, 1.08, size=(h, w)).astype(np.float32)

    poses: list[mmvii_ori.MMVIICameraPose] = []
    images: list[ImageInfo] = []
    for ci in range(n_caps):
        rr, cc = divmod(ci, cols)
        cm = (x0 + 20.0 + cc * 25.0, y0 + 20.0 + rr * 25.0, z0 + 60.0)
        for bname, ms_idx, veg_r, soil_r, lever in band_defs:
            fname = f"IMG_{ci + 1:04d}_{ms_idx}.tif"
            # Left half vegetation, right half bare soil
            val = np.where(np.arange(w)[None, :] < w // 2, veg_r, soil_r).astype(np.float32) * base_tex
            u16 = np.clip(np.rint(val * reflmod.REFLECTANCE_U16_SCALE), 0, 65535).astype(np.uint16)
            Image.fromarray(u16).save(root / fname)
            ext = rigmod.SlaveExtrinsics("Blue", bname, n_caps, lever, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0)
            c_cam, r_cam = (cm, R_nadir) if bname == "Blue" else rigmod.slave_pose_from_master(cm, R_nadir, ext)
            poses.append(mmvii_ori.MMVIICameraPose(fname, "MSCam", c_cam, r_cam))
            images.append(ImageInfo(path=fname, band=bname, band_index=ms_idx, width=w, height=h, lon=-123.0, lat=49.25, alt=cm[2]))

    ori_dir = root / "MMVII-PhgrProj" / "Ori" / "MSOri"
    mmvii_ori.write_orientation(ori_dir, mmvii_ori.MMVIIOrientation("MSOri", ori_dir, poses, {"MSCam": cal}))

    span = max((cols - 1) * 25.0 + 70.0, 70.0)
    gsd = span / float(preset.ms_ortho_grid)
    crs = CRS.from_epsg(32610)
    settings = orthomod.OrthoSettings(
        dem=None,
        dem_label="msbench",
        height=z0,
        resolution=gsd,
        resampling=orthomod.RESAMPLING[1],
        multispectral=True,
        use_reflectance=False,
        spectral_indices=("NDVI", "NDRE"),
    )

    def run() -> str:
        res = orthomod.orthorectify_multispectral(ori_dir, root, crs, images, settings)
        return f"{len(res.products)} products"

    mpx_est = (preset.ms_ortho_grid * preset.ms_ortho_grid * 5) / 1e6
    return _measure(
        "ms_ortho",
        f"{n_caps} caps x 5 bands -> ~{preset.ms_ortho_grid}x{preset.ms_ortho_grid} + NDVI/NDRE",
        mpx_est,
        "Mpx",
        preset.budgets_s.get("ms_ortho"),
        run,
    )


def _bench_masks(preset: Preset, work: Path) -> BenchResult:
    rng = np.random.default_rng(701)
    w, h = preset.mask_size
    n = preset.mask_images
    mdir = work / "masks_bench"
    mdir.mkdir(parents=True, exist_ok=True)
    bg = rng.integers(85, 115, (h, w, 3), dtype=np.uint8)
    bg_p = mdir / "bg.jpg"
    Image.fromarray(bg, "RGB").save(bg_p, quality=90)
    fg = bg.copy()
    fg[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = [200, 65, 45]
    rel_paths: list[str] = []
    for i in range(n):
        fn = f"turn_{i:03d}.jpg"
        Image.fromarray(fg, "RGB").save(mdir / fn, quality=90)
        rel_paths.append(fn)
    cfg = masksmod.BackgroundMaskConfig()

    def run() -> str:
        stats = masksmod.generate_masks_from_background_batch(mdir, rel_paths, bg_p, cfg)
        mean_pct = sum(s.valid_pct for s in stats) / max(1, len(stats))
        return f"{len(stats)} masks, mean_fg={mean_pct:.1f}%"

    return _measure(
        "masks",
        f"{n} imgs ({w}x{h}) shadow-tolerant morph masks",
        float(n),
        "img",
        preset.budgets_s.get("masks"),
        run,
    )


def _bench_mesh_obj(preset: Preset, work: Path) -> BenchResult:
    rng = np.random.default_rng(702)
    n = preset.mesh_dem_size
    xs = np.linspace(0.0, 6.0, n, dtype=np.float32)
    dem = (10.0 + 3.0 * np.sin(xs)[:, None] * np.cos(xs)[None, :]).astype(np.float32)
    mdir = work / "mesh_bench"
    mdir.mkdir(parents=True, exist_ok=True)
    dem_tif = mdir / "dem.tif"
    geodata.write_geotiff(dem_tif, dem, (0.0, float(n) * 0.5, 0.0, float(n) * 0.5))
    ortho_png = mdir / "ortho.png"
    Image.fromarray(rng.integers(40, 220, (n, n, 3), dtype=np.uint8), "RGB").save(ortho_png)
    out_obj = mdir / "model.obj"

    def run() -> str:
        info = meshmod.build_mesh_from_dem(dem_tif, out_obj, stride=1, ortho_texture=ortho_png)
        return f"{info['faces']:,} tris"

    ktri = (2 * (n - 1) * (n - 1)) / 1000.0
    return _measure(
        "mesh_obj",
        f"{n}x{n} DEM -> ~{int(round(ktri))}k tris OBJ+MTL",
        ktri,
        "ktri",
        preset.budgets_s.get("mesh_obj"),
        run,
    )


def _bench_lidar_icp(preset: Preset, _work: Path) -> BenchResult:
    import math

    rng = np.random.default_rng(703)
    half = max(64, preset.lidar_icp_pts // 2)
    wall_a = np.column_stack([rng.uniform(0, 10, half), np.zeros(half), rng.uniform(0, 6, half)])
    wall_b = np.column_stack([np.zeros(half), rng.uniform(0, 8, half), rng.uniform(0, 6, half)])
    tgt = np.vstack([wall_a, wall_b])
    az = math.radians(10.0)
    Rz = np.array([[math.cos(az), -math.sin(az), 0.0], [math.sin(az), math.cos(az), 0.0], [0.0, 0.0, 1.0]])
    src = (tgt - np.array([0.4, -0.3, 0.2])) @ Rz
    vox_cloud = lidarmod.TLSCloud(xyz=rng.uniform(-20.0, 20.0, (preset.lidar_voxel_pts, 3)))

    def run() -> str:
        ds = lidarmod.voxel_downsample(vox_cloud, 0.2)
        res = lidarmod.align_tls_to_reference(src, tgt, allow_scale=False, max_iterations=40)
        return f"vox={ds.count:,}, rms={res.rms_after:.5f}"

    kpts = (preset.lidar_voxel_pts + len(src)) / 1000.0
    return _measure(
        "lidar_icp",
        f"{preset.lidar_voxel_pts // 1000}k voxel + {len(src):,} pt ICP",
        kpts,
        "kpt",
        preset.budgets_s.get("lidar_icp"),
        run,
    )


def _bench_sift_match(preset: Preset, work: Path) -> BenchResult:
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "sift_match benchmark requires opencv-python-headless (optional dependency)."
        ) from exc

    rng = np.random.default_rng(4901)
    n_imgs = preset.sift_images
    w, h = preset.sift_size
    sdir = work / "sift_match_bench"
    sdir.mkdir(parents=True, exist_ok=True)

    # Synthesize a textured aerial mosaic with rich multi-scale features, then crop
    # overlapping camera frames (60% forward overlap across 2 flight strips).
    cols_grid = max(2, n_imgs // 2)
    rows_grid = max(1, (n_imgs + cols_grid - 1) // cols_grid)
    step_x, step_y = int(w * 0.35), int(h * 0.45)
    canvas_w = w + (cols_grid - 1) * step_x + 32
    canvas_h = h + (rows_grid - 1) * step_y + 32
    canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    for scale in (8, 24, 64):
        low = rng.normal(0.0, 45.0, (max(2, canvas_h // scale), max(2, canvas_w // scale))).astype(np.float32)
        canvas += cv2.resize(low, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)
    # Add crisp high-contrast blobs/corners so SIFT hits keypoint_limit reliably
    for _ in range(max(1200, n_imgs * 150)):
        cx = int(rng.integers(12, canvas_w - 12))
        cy = int(rng.integers(12, canvas_h - 12))
        rad = int(rng.integers(3, 11))
        val = float(rng.choice([-110.0, 110.0]))
        cv2.circle(canvas, (cx, cy), rad, val, -1)
    mosaic = np.clip(128.0 + canvas, 0.0, 255.0).astype(np.uint8)

    rel_paths: list[str] = []
    positions_xy: dict[str, tuple[float, float]] = {}
    for i in range(n_imgs):
        r, c = divmod(i, cols_grid)
        x0, y0 = 16 + c * step_x, 16 + r * step_y
        crop = mosaic[y0:y0 + h, x0:x0 + w]
        fname = f"frame_{i:03d}.jpg"
        cv2.imwrite(str(sdir / fname), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rel_paths.append(fname)
        positions_xy[fname] = (float(x0 + w * 0.5), float(y0 + h * 0.5))

    opts = tpmod.MatchOptions(
        downscale=1,
        keypoint_limit=preset.sift_keypoints,
        tiepoint_limit=4000,
        reference_preselection=True,
        max_pair_distance_m=float(max(step_x, step_y) * 2.1),
        min_track_len=2,
        workers=0,
    )

    def run() -> str:
        tp = tpmod.match_photos_opencv(sdir, rel_paths, name="BenchSIFT", options=opts, positions_xy=positions_xy)
        return (
            f"workers={tp.metadata.get('workers_used', 1)}, "
            f"pairs={tp.metadata.get('verified_pairs', 0)}, tracks={len(tp.tracks)}"
        )

    n_pairs = sum(
        1
        for i in range(n_imgs)
        for j in range(i + 1, n_imgs)
        if np.hypot(
            positions_xy[rel_paths[i]][0] - positions_xy[rel_paths[j]][0],
            positions_xy[rel_paths[i]][1] - positions_xy[rel_paths[j]][1],
        ) <= opts.max_pair_distance_m
    )
    return _measure(
        "sift_match",
        f"{n_imgs}x {w}x{h} SIFT ({preset.sift_keypoints} kp, {n_pairs} pairs)",
        float(n_pairs),
        "pair",
        preset.budgets_s.get("sift_match"),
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
    "ground_class": _bench_ground_class,
    "dem_contours": _bench_dem_contours,
    "stockpile_vol": _bench_stockpile_vol,
    "ms_ortho": _bench_ms_ortho,
    "masks": _bench_masks,
    "mesh_obj": _bench_mesh_obj,
    "lidar_icp": _bench_lidar_icp,
    "sift_match": _bench_sift_match,
}


def run_suite(
    preset_name: str = "ci",
    cases: Sequence[str] | None = None,
) -> dict:
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; expected one of {tuple(PRESETS)}")
    preset = PRESETS[preset_name]
    default_selected = preset.default_cases if preset.default_cases is not None else ALL_CASES
    selected = list(default_selected if not cases else cases)
    for c in selected:
        if c not in _RUNNERS:
            raise ValueError(f"Unknown benchmark case {c!r}; expected one of {tuple(_RUNNERS)}")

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
