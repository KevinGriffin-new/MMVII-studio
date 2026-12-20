"""Exercise the export measurement without downloading photos or requiring native MMVII."""
import runpy
from pathlib import Path

import numpy as np
import pytest

from mmvii_studio import lens, mmvii_ori, tiepoints



def test_export_uses_camera_scale_and_withholds_targets(tmp_path):
    cal = lens.Calibration("test", 1200, 800, 1000)
    poses = [mmvii_ori.MMVIICameraPose(str(i), "c", center, np.eye(3))
             for i, center in enumerate([(0, 0, 0), (1, 0, 0), (0, 1, 0)])]
    ori = mmvii_ori.MMVIIOrientation("test", tmp_path, poses, {"c": cal})
    origin = np.array([414200., 6634700., 0.])
    gps = {p.image: origin + 2 * np.asarray(p.center) for p in poses}

    def track(label, point):
        return tiepoints.TiePointTrack(label, [
            (p.image, *mmvii_ori.project_world_points(p, cal, np.array(point))) for p in poses])

    points = [track(1, (0.5, 0.5, 10))]
    checks = [track(7, (0, 0, 10)), track(11, (1, 0, 10))]
    survey = origin + [[0, 0, 20], [2.5, 0, 20.1]]
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_aerial.py"
    evaluate = runpy.run_path(str(script))["evaluate"]
    result = evaluate(tmp_path, ori, gps, points, checks, survey)
    assert result["baseline_m"] == pytest.approx(2.0)
    assert result["horizontal_errors_m"] == pytest.approx([0, 0.5], abs=1e-8)
    assert result["height_errors_m"] == pytest.approx([0, -0.1], abs=1e-8)
    assert result["sparse_points"] == 1
