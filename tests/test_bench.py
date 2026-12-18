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
