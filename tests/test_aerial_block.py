"""Offline control separation and aerial profiling checks."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_similarity_excludes_checkpoints_and_unmeasured_target(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import check_aerial_block as block

    assert set(block.CONTROLS).isdisjoint(block.CHECKS)
    assert 12 not in block.CONTROLS + block.CHECKS
    rng = np.random.default_rng(42)
    model = {i: rng.normal(size=3) for i in block.CONTROLS + block.CHECKS}
    survey = {i: xyz * 3 + [414200., 6634700., 0.] for i, xyz in model.items()}
    survey[2] += [3., 4., -2.]
    report = block.score(model, survey)
    assert report["rmse_horizontal_m"] == pytest.approx(2.5)
    assert report["rmse_height_m"] == pytest.approx(1.)
    assert report["residuals_ENH_m"][2] == pytest.approx([-3., -4., 2.])
    np.testing.assert_allclose(report["residuals_ENH_m"][7], 0, atol=1e-8)


def test_profile_preserves_failure_and_stops_before_products(tmp_path):
    out = tmp_path / "results"
    cmd = [sys.executable, str(ROOT / "scripts/profile_aerial.py"), str(tmp_path), str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode != 0
    report = json.loads((out / "profile.json").read_text())
    assert list(report) == ["sparse"]
    assert report["sparse"]["exit_code"] == result.returncode
    assert report["sparse"]["seconds"] > 0
    assert any(s["name"] == "prepare" for s in report["sparse"]["sub_stages"])
    if sys.platform.startswith(("linux", "darwin")):
        assert report["sparse"]["python_peak_mib"] > 0
    summary = json.loads((out / "profile_summary.json").read_text())
    assert summary["repeats"] == 1
    assert summary["machine"]["cpu_count"] >= 1
    assert "Whole-stage summary" in (out / "stage_table.md").read_text()


def test_stage_recorder_exclusive_peak_attribution_and_repeats(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import profile_aerial as prof

    # Simulate monotonically increasing ru_maxrss to verify exclusive parent/child deltas:
    # orthorectify starts at 1000 MiB, allocates +400 MiB itself (to 1400),
    # then ortho_seam_mismatch jumps +3200 MiB (to 4600), then write_geotiff adds +50 MiB (to 4650).
    peaks = iter([
        {"python_peak_mib": 1000.0, "child_peak_mib": 0.0},  # enter orthorectify
        {"python_peak_mib": 1400.0, "child_peak_mib": 0.0},  # enter ortho_seam_mismatch
        {"python_peak_mib": 4600.0, "child_peak_mib": 0.0},  # exit ortho_seam_mismatch
        {"python_peak_mib": 4600.0, "child_peak_mib": 0.0},  # enter ortho_write_geotiff
        {"python_peak_mib": 4650.0, "child_peak_mib": 0.0},  # exit ortho_write_geotiff
        {"python_peak_mib": 4650.0, "child_peak_mib": 0.0},  # exit orthorectify
    ])
    monkeypatch.setattr(prof, "_peak_rss_mib", lambda: next(peaks))
    monkeypatch.setattr(prof, "_current_rss_mib", lambda: 1000.0)

    rec = prof.StageRecorder()

    def seam():
        return "seams"

    def write_tif():
        return "tif"

    def ortho_parent():
        rec.record_call("ortho_seam_mismatch", seam)
        rec.record_call("ortho_write_geotiff", write_tif)

    rec.record_call("orthorectify", ortho_parent)
    subs = {s["name"]: s for s in rec.to_list()}
    assert subs["orthorectify"]["python_peak_delta_mib"] == pytest.approx(3650.0)
    assert subs["orthorectify"]["python_peak_self_delta_mib"] == pytest.approx(400.0)
    assert subs["ortho_seam_mismatch"]["parent"] == "orthorectify"
    assert subs["ortho_seam_mismatch"]["python_peak_self_delta_mib"] == pytest.approx(3200.0)
    assert subs["ortho_write_geotiff"]["python_peak_self_delta_mib"] == pytest.approx(50.0)
    assert prof._dominant_peak_driver(rec.to_list())["name"] == "ortho_seam_mismatch"

    # Aggregation across 3 repeats keeps medians and min/max spread
    runs = [
        {"seconds": s, "exit_code": 0, "python_peak_mib": pk, "child_peak_mib": 100.0,
         "sub_stages": [
             {"name": "stereo_pair", "calls": 29, "seconds": s * 0.4, "python_peak_self_delta_mib": 200.0},
             {"name": "ortho_seam_mismatch", "parent": "orthorectify", "calls": 1, "seconds": s * 0.2,
              "python_peak_self_delta_mib": pk - 1000.0},
         ]}
        for s, pk in ((75.0, 4600.0), (77.0, 4700.0), (76.0, 4650.0))
    ]
    agg = prof._aggregate_runs(runs)
    assert agg["repeats"] == 3
    assert agg["seconds"] == 76.0
    assert (agg["seconds_min"], agg["seconds_max"]) == (75.0, 77.0)
    assert agg["python_peak_mib"] == 4650.0
    assert agg["dominant_python_peak_stage"] == "ortho_seam_mismatch"
    md = prof.format_stage_table({"products": agg}, {"platform": "test-os", "cpu_count": 6, "python": "3.12"}, 3)
    assert "ortho_seam_mismatch" in md
    assert "75.000–77.000" in md

    assert prof._mmvii_step_label(["OriBundleAdj", ".*", "InitGlob", "Constrained"]) == "mmvii:OriBundleAdj:Constrained"
    assert prof._mmvii_step_label(["OriPoseEstimRelAllPairs", "RelInit"]) == "mmvii:OriPoseEstimRelAllPairs"

    # Wrapped callables accepting kwargs named `name`, `fn`, or `sample_live_rss` must not collide.
    class _Holder:
        @staticmethod
        def match(root, *, name="default", fn=None, sample_live_rss=False):
            return (root, name, fn, sample_live_rss)

    monkeypatch.setattr(prof, "_peak_rss_mib", lambda: {"python_peak_mib": 100.0, "child_peak_mib": 0.0})
    rec2 = prof.StageRecorder()
    rec2.wrap(_Holder, "match", "match_photos_opencv")
    assert _Holder.match("r", name="Studio", fn="x", sample_live_rss=True) == ("r", "Studio", "x", True)


def test_native_disparity_uses_principal_point_offset(monkeypatch, tmp_path):
    cv = pytest.importorskip("cv2")
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.compare_aerial_rectification import native_points
    from mmvii_studio import lens, mmvii_ori
    from mmvii_studio.local_frame import LocalFrame

    # At 160 m the 16 m baseline gives a 20 pixel disparity at quarter scale.
    # A 4 pixel shift of the right principal point reduces the observed value to 16.
    image = np.random.default_rng(42).integers(0, 256, (384, 768), dtype=np.uint8)
    for i, name in enumerate(("a.tif", "b.tif")):
        cal = lens.Calibration("test", 768, 384, 800, cx=i * 16)
        pose = mmvii_ori.MMVIICameraPose(name, name + "-Calib", (16. * i, 0., 0.), np.eye(3))
        mmvii_ori.write_mmvii_pose(tmp_path / f"Ori-PerspCentral-{name}.xml", pose)
        mmvii_ori.write_mmvii_calibration(tmp_path / (pose.calib_name + ".xml"), pose.calib_name, cal)
        assert cv.imwrite(str(tmp_path / name), np.roll(image, -64 * i, axis=1))
        assert cv.imwrite(str(tmp_path / ("mask_" + name)), np.full_like(image, 255))
    frame = LocalFrame(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), 1)
    xyz = native_points(tmp_path, frame, np.zeros(3))
    assert len(xyz) > 1000
    assert np.median(xyz[:, 2]) == pytest.approx(160., abs=0.5)


def test_native_timeout_is_per_step_and_opt_in(tmp_path, monkeypatch):
    from mmvii_studio import mmvii, mmvii_sfm as sfm

    timeouts = []
    monkeypatch.setattr(mmvii, "run_job", lambda args, **kw: timeouts.append(kw["timeout"]))
    sfm.run_align_pipeline(tmp_path, sfm.AlignConfig(), step_timeout=3600)
    assert timeouts == [3600] * 5
    sfm.run_optimize_cameras(tmp_path, sfm.OptimizeConfig())
    assert timeouts[-1] == 600
