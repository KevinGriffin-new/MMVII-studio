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
    if sys.platform.startswith(("linux", "darwin")):
        assert report["sparse"]["python_peak_mib"] > 0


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
