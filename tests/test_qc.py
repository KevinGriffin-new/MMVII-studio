import numpy as np
import pytest

from mmvii_studio import geodata, qc

# ASPRS Positional Accuracy Standards Ed. 2 v2 (2024), Appendix D, Table D.1: errors (map minus
# survey) of 5 check points, target RMSE_H 15 cm and RMSE_V 10 cm, survey RMSE_H2 1.9 cm, V2 2.2 cm
DX = [-0.140, -0.100, 0.017, -0.070, 0.130]
DY = [-0.070, -0.100, -0.070, 0.150, 0.120]
DZ = [-0.071, 0.010, 0.102, -0.100, 0.087]


def _points():
    return [qc.CheckPoint(f"P{k}", 1000.0 + k, 2000.0, 50.0, mx=1000.0 + k + dx, my=2000.0 + dy, mz=50.0 + dz)
            for k, (dx, dy, dz) in enumerate(zip(DX, DY, DZ))]


def test_asprs_appendix_d_example():
    a = qc.assess(_points(), rmse_h2=0.019, rmse_v2=0.022, target_h=0.15, target_v=0.10)
    assert (a.x.rmse, a.y.rmse) == pytest.approx((0.102, 0.107), abs=1e-3)  # the standard rounds
    assert (a.rmse_h1, a.rmse_v1) == pytest.approx((0.147, 0.081), abs=5e-4)
    assert (a.rmse_h, a.rmse_v, a.rmse_3d) == pytest.approx((0.148, 0.084, 0.170), abs=1.5e-3)
    assert (a.x.mean, a.y.mean, a.z.mean) == pytest.approx((-0.033, 0.006, 0.006), abs=5e-4)
    assert (a.x.std, a.y.std, a.z.std) == pytest.approx((0.108, 0.119, 0.091), abs=5e-4)
    assert a.meets_h and a.meets_v and not a.blunders
    assert any("Only 5 horizontal check points" in w for w in a.warnings)
    st = qc.statements(a)
    assert "ONLY 5 checkpoints" in st[0] and "15.0(cm) RMSEH" in st[0] and "RMSEH = 14.8(cm)" in st[0]
    assert "NVA" in st[1]


def test_blunders_bias_roles_and_full_statement():
    pts = _points() * 6  # 30 points
    pts[0] = qc.CheckPoint("bad", 0.0, 0.0, 0.0, mx=0.5, my=0.0, mz=0.0)
    pts[1] = qc.CheckPoint("gcp", 0.0, 0.0, 0.0, role="Control", mx=9.0, my=9.0)
    a = qc.assess(pts, target_h=0.15, target_v=0.10)
    assert a.n_h == 29 and any(b.startswith("bad: X error +0.500") for b in a.blunders)
    assert qc.statements(a)[0].startswith("This data set was tested to meet ASPRS") is False  # 29 < 30
    biased = [qc.CheckPoint(f"B{k}", 0.0, 0.0, None, mx=0.05, my=0.0) for k in range(30)]
    b = qc.assess(biased, target_h=0.15)
    assert any("Mean X error +0.050" in w for w in b.warnings)
    assert qc.statements(b)[0].startswith("This data set was tested to meet ASPRS")
    c = qc.assess(pts, role="Control")
    assert c.n_h == 1 and c.rmse_h1 == pytest.approx(9 * 2 ** 0.5)


def test_dem_heights_use_the_containing_pixel():
    dem = geodata.Raster(np.array([[1.0, 2.0], [3.0, np.nan]], np.float32)[:, :, None], (0.0, 2.0, 0.0, 2.0))
    pts = [qc.CheckPoint("a", 0.9, 1.9, 1.5), qc.CheckPoint("b", 1.1, 0.1, 0.0), qc.CheckPoint("c", 5.0, 5.0, 0.0)]
    qc.dem_heights(pts, dem, offset=0.5)
    assert pts[0].mz == 1.5 and pts[0].dz == 0.0 and pts[1].mz is None and pts[2].mz is None


def test_nodata_holes():
    valid = np.zeros((20, 20), bool)
    valid[2:18, 2:18] = True
    assert qc.nodata_holes(valid) == (0, 0)  # the border is outside, not a hole
    valid[5:7, 5:8] = False
    valid[12, 12] = False
    assert qc.nodata_holes(valid) == (2, 7)


def test_state_round_trip(tmp_path):
    pts = _points()
    pts[0].role, pts[0].note = "Control", "used in AT"
    qc.save(tmp_path, {"points": qc.points_to_state(pts), "target_h": 0.05})
    state = qc.load(tmp_path)
    back = qc.points_from_state(state)
    assert back == pts and state["target_h"] == 0.05
    qc.write_residuals(tmp_path / "r.csv", back)
    assert (tmp_path / "r.csv").read_text().splitlines()[1].startswith("P0,Control,1000.0,2000.0,50.0")
