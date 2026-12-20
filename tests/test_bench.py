"""Tests for the timed benchmark harness and vectorized tie-point numerical parity."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from mmvii_studio import bench
from mmvii_studio import lens as lensmod
from mmvii_studio import mmvii_ori
from mmvii_studio import tiepoints as tpmod


def test_vectorized_compute_tiepoint_metrics_matches_single_track_exact(tmp_path):
    """Batched NumPy triangulation must match single-track triangulate_track() across
    2-view, 3-view, 5-view, distorted, noisy, and invalid/unsolvable tracks."""
    rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    cal = lensmod.Calibration("MMVII", width=1000, height=800, f=800.0,
                              cx=5.0, cy=-3.0, k1=-0.02, k2=0.004, p1=0.0005, p2=-0.0003, b1=1.2, b2=-0.4)
    poses = [
        mmvii_ori.MMVIICameraPose(f"cam{i}.jpg", "Cal1", (-20.0 + 10.0 * i, 2.0 * (i % 2), 50.0), rot)
        for i in range(5)
    ]
    ori = mmvii_ori.MMVIIOrientation("Ori", tmp_path / "Ori", poses=poses, calibrations={"Cal1": cal})

    def obs_for(X: np.ndarray, idxs: list[int], noise: tuple[float, float] = (0.0, 0.0)):
        out = []
        for k, idx in enumerate(idxs):
            u, v = mmvii_ori.project_world_points(poses[idx], cal, X)
            dx, dy = noise if k == len(idxs) - 1 else (0.0, 0.0)
            out.append((poses[idx].image, float(u + dx), float(v + dy)))
        return out

    tracks = [
        tpmod.TiePointTrack(1, obs_for(np.array([0.0, 0.0, 0.0]), [0, 2])),                      # 2-view
        tpmod.TiePointTrack(2, obs_for(np.array([3.0, -2.0, 1.0]), [0, 1, 3], (0.4, -0.3))),    # 3-view noisy
        tpmod.TiePointTrack(3, obs_for(np.array([-2.0, 4.0, -1.0]), [0, 1, 2, 3, 4], (2.0, 0.0))),  # 5-view fallback
        tpmod.TiePointTrack(4, [("missing.jpg", 100.0, 100.0), ("cam0.jpg", 500.0, 400.0)]),    # <2 valid cams
    ]
    tp = tpmod.TiePointSet("Parity", tracks=tracks)

    batched = tpmod.compute_tiepoint_metrics(tp, ori)
    single = [tpmod.triangulate_track(t, ori) for t in tracks]

    for b, s in zip(batched, single):
        assert b.track_id == s.track_id
        assert b.image_count == s.image_count
        assert b.triangulated == s.triangulated
        if s.triangulated:
            assert np.allclose(b.xyz, s.xyz, atol=1e-9)
            assert b.reprojection_error_px == pytest.approx(s.reprojection_error_px, rel=1e-9, abs=1e-9)
            assert b.max_reprojection_error_px == pytest.approx(s.max_reprojection_error_px, rel=1e-9, abs=1e-9)
            assert b.reconstruction_uncertainty == pytest.approx(s.reconstruction_uncertainty, rel=1e-9, abs=1e-9)
            assert b.projection_accuracy == pytest.approx(s.projection_accuracy, rel=1e-9, abs=1e-9)
            assert b.max_ray_angle_deg == pytest.approx(s.max_ray_angle_deg, rel=1e-9, abs=1e-9)
        else:
            assert b.xyz is None and math.isinf(b.reprojection_error_px)


def test_bench_suite_cli_reports_and_regression_check(tmp_path):
    jout = tmp_path / "bench.json"
    mout = tmp_path / "bench.md"
    rc = bench.main([
        "--preset", "small",
        "--only", "track_build,mmvii_ori_io,clean_tiepoints",
        "--check-budgets",
        "--json-out", str(jout),
        "--markdown-out", str(mout),
    ])
    assert rc == 0
    report = json.loads(jout.read_text(encoding="utf-8"))
    assert report["preset"] == "small"
    assert report["all_budgets_passed"] is True
    assert [r["name"] for r in report["results"]] == ["track_build", "mmvii_ori_io", "clean_tiepoints"]
    assert "MMVII Studio Performance Benchmark" in mout.read_text(encoding="utf-8")

    # Regression detection catches a synthetic slowdown against a faster baseline
    faster_base = json.loads(jout.read_text(encoding="utf-8"))
    for r in faster_base["results"]:
        r["elapsed_s"] = max(1e-6, r["elapsed_s"] * 0.2)
    regs = bench.check_regressions(report, faster_base, max_regression_pct=25.0)
    assert len(regs) == 3
    md_cmp = bench.format_markdown(report, faster_base)
    assert "vs Baseline" in md_cmp


def test_morph_min_2d_van_herk_matches_naive_exact():
    """O(H*W) van Herk / Gil-Werman _morph_min_2d must match naive O(H*W*r) sliding min exactly,
    including NaNs, all-NaN rows, and radii >= width."""
    from mmvii_studio import dense as densemod

    def naive_min_2d(grid: np.ndarray, r: int) -> np.ndarray:
        if r <= 0:
            return grid.copy()
        tmp = grid.copy()
        for d in range(1, r + 1):
            left = np.full_like(grid, np.nan)
            left[:, d:] = grid[:, :-d]
            right = np.full_like(grid, np.nan)
            right[:, :-d] = grid[:, d:]
            tmp = np.fmin(tmp, np.fmin(left, right))
        out = tmp.copy()
        for d in range(1, r + 1):
            up = np.full_like(tmp, np.nan)
            up[d:, :] = tmp[:-d, :]
            down = np.full_like(tmp, np.nan)
            down[:-d, :] = tmp[d:, :]
            out = np.fmin(out, np.fmin(up, down))
        return out

    rng = np.random.default_rng(42)
    grid = rng.normal(100.0, 5.0, size=(37, 29)).astype(np.float32)
    # Inject sparse NaNs + an entire NaN row + NaN corner
    grid[rng.random(grid.shape) < 0.12] = np.nan
    grid[5, :] = np.nan
    grid[0, 0] = np.nan

    for radius in (0, 1, 2, 5, 13, 28, 40):
        got = densemod._morph_min_2d(grid, radius)
        ref = naive_min_2d(grid, radius)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
        ok = np.isfinite(ref)
        np.testing.assert_allclose(got[ok], ref[ok], rtol=0.0, atol=1e-6)


def test_ncc_shift_fft_matches_direct_loop_exact():
    """FFT + summed-area-table _ncc_shift must match direct nested-loop NCC to machine precision."""
    from mmvii_studio import ortho as orthomod

    def naive_ncc(a: np.ndarray, b: np.ndarray, search: int):
        n = a.shape[0]
        core = slice(search, n - search)
        ta = a[core, core].astype(np.float64)
        ta = ta - ta.mean()
        na = float(np.sqrt((ta * ta).sum()))
        if na == 0.0:
            return None
        scores = np.full((2 * search + 1, 2 * search + 1), -1.0)
        for i in range(-search, search + 1):
            for j in range(-search, search + 1):
                tb = b[search + i:n - search + i, search + j:n - search + j].astype(np.float64)
                tb = tb - tb.mean()
                nb = float(np.sqrt((tb * tb).sum()))
                if nb > 0:
                    scores[i + search, j + search] = float((ta * tb).sum() / (na * nb))
        i, j = np.unravel_index(np.argmax(scores), scores.shape)
        def refine(m1, c, p1):
            d = m1 - 2 * c + p1
            return 0.5 * (m1 - p1) / d if d < 0 else 0.0
        di = refine(scores[i - 1, j], scores[i, j], scores[i + 1, j]) if 0 < i < 2 * search else 0.0
        dj = refine(scores[i, j - 1], scores[i, j], scores[i, j + 1]) if 0 < j < 2 * search else 0.0
        return i - search + di, j - search + dj, float(scores[i, j])

    rng = np.random.default_rng(7)
    base = rng.normal(120.0, 35.0, size=(48, 48)).astype(np.float32)
    shifted = np.roll(np.roll(base, 3, axis=0), -2, axis=1) + rng.normal(0.0, 1.5, size=(48, 48)).astype(np.float32)

    got = orthomod._ncc_shift(base, shifted, 6)
    ref = naive_ncc(base, shifted, 6)
    assert got is not None and ref is not None
    assert got[0] == pytest.approx(ref[0], abs=1e-11)
    assert got[1] == pytest.approx(ref[1], abs=1e-11)
    assert got[2] == pytest.approx(ref[2], abs=1e-11)

    # Flat constant patch returns None cleanly
    flat = np.full((48, 48), 42.0, dtype=np.float32)
    assert orthomod._ncc_shift(flat, shifted, 6) is None


def test_phase5_to_7_benchmarks_small(tmp_path):
    """Run all 4 new Phase 5-7 benchmark cases on the small preset with budget checks."""
    jout = tmp_path / "p57.json"
    rc = bench.main([
        "--preset", "small",
        "--only", "ground_class,dem_contours,stockpile_vol,ms_ortho",
        "--check-budgets",
        "--json-out", str(jout),
    ])
    assert rc == 0
    rep = json.loads(jout.read_text(encoding="utf-8"))
    assert rep["all_budgets_passed"] is True
    assert [r["name"] for r in rep["results"]] == ["ground_class", "dem_contours", "stockpile_vol", "ms_ortho"]


def test_wave2_accelerations_exact_parity_and_benchmarks(tmp_path):
    """Verify exact numerical parity of integral-image binary morph, packed int64 voxel downsample,
    VTK/float32 NN index, and Phase 8 benchmark stages."""
    from mmvii_studio import dense as densemod
    from mmvii_studio import lidar as lidarmod
    from mmvii_studio import masks as masksmod

    rng = np.random.default_rng(123)
    # 1. Binary morphology integral-image vs float morphological min/max
    m = rng.random((97, 113)) > 0.45
    for r in (1, 2, 5, 11):
        np.testing.assert_array_equal(
            masksmod._morph_binary_erode(m, r),
            densemod._morph_min_2d(m.astype(np.float32), r) > 0.5,
        )
        np.testing.assert_array_equal(
            masksmod._morph_binary_dilate(m, r),
            densemod._morph_max_2d(m.astype(np.float32), r) > 0.5,
        )

    # 2. Packed int64 voxel_downsample matches 2D np.unique(keys, axis=0) exactly
    pts = rng.uniform(-50.0, 50.0, size=(2000, 3))
    cloud = lidarmod.TLSCloud(xyz=pts)
    ds = lidarmod.voxel_downsample(cloud, 1.5)
    keys = np.floor(pts / 1.5).astype(np.int64)
    _, ref_idx = np.unique(keys, axis=0, return_index=True)
    ref_idx.sort()
    np.testing.assert_array_equal(ds.xyz, pts[ref_idx])

    # 3. _TargetNNIndex matches exact brute-force L2 nearest neighbors
    src_q = rng.uniform(-5.0, 5.0, size=(200, 3))
    dst_q = rng.uniform(-5.0, 5.0, size=(300, 3))
    idx_fast, d_fast = lidarmod._TargetNNIndex(dst_q).query(src_q)
    d2_ref = np.sum((src_q[:, None, :] - dst_q[None, :, :]) ** 2, axis=2)
    idx_ref = np.argmin(d2_ref, axis=1)
    d_ref = np.sqrt(d2_ref[np.arange(len(src_q)), idx_ref])
    np.testing.assert_allclose(d_fast, d_ref, rtol=1e-6, atol=1e-6)

    # 4. Run new Phase 8 benchmark stages on small preset
    jout = tmp_path / "p8.json"
    rc = bench.main([
        "--preset", "small",
        "--only", "masks,mesh_obj,lidar_icp",
        "--check-budgets",
        "--json-out", str(jout),
    ])
    assert rc == 0
    rep = json.loads(jout.read_text(encoding="utf-8"))
    assert rep["all_budgets_passed"] is True
    assert [r["name"] for r in rep["results"]] == ["masks", "mesh_obj", "lidar_icp"]


