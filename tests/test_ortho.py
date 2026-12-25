import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from pyproj import CRS

from mmvii_studio import geodata
from mmvii_studio import lens as lensmod
from mmvii_studio import metashape as ms
from mmvii_studio import ortho

sys.path.insert(0, str(Path(__file__).parent))
import synth  # noqa: E402

UTM10 = CRS.from_epsg(32610)
DEM = Path("Metashape-Reference") / "dem.tif"  # under the project, where the image scan skips it


def test_project_matches_pinhole_and_radial_model():
    cal = lensmod.Calibration("t", 400, 300, 800.0, cx=3.0, cy=-2.0, k1=-0.1, k2=0.02)
    u, v = ortho.project(cal, np.array([[0.0, 0.1], [0.0, 0.0], [10.0, 1.0]]))
    assert (u[0], v[0]) == pytest.approx((203.0, 148.0))  # on the axis: the principal point
    r = 0.1 * 800  # 80 px from the principal point, displaced radially as lens.Calibration says
    assert u[1] - 203.0 == pytest.approx(r + cal.radial_px(r))
    assert np.isnan(ortho.project(cal, np.array([[0.0], [0.0], [-1.0]]))[0][0])  # behind


def test_resampling_on_a_ramp():
    img = np.tile(np.arange(10, dtype=np.float32), (8, 1))[:, :, None]  # value = column
    u, v = np.array([3.5, 4.0, 4.25]), np.array([4.0, 4.0, 4.0])
    assert ortho.resample(img, u, v, ortho.RESAMPLING[0])[:, 0].tolist() == [3, 4, 4]
    for m in ortho.RESAMPLING[1:]:  # linear values are reproduced exactly
        assert ortho.resample(img, u, v, m)[:, 0] == pytest.approx([3.0, 3.5, 3.75])


def test_local_frames_geocentric_and_enu():
    f = ortho.LocalFrames(UTM10)
    p = f.ecef([491000.0], [5455000.0], [0.0])[:, 0]
    assert np.linalg.norm(p) == pytest.approx(6_366_000, abs=5000)  # on the ellipsoid at 49° N
    up = f.enu(491000.0, 5455000.0)[2]
    q = f.ecef([491000.0], [5455000.0], [10.0])[:, 0]
    assert q - p == pytest.approx(10 * up, abs=1e-6)
    with pytest.raises(ortho.OrthoError):
        ortho.LocalFrames(CRS.from_epsg(4326))


def test_geotiff_round_trip_and_dem_sampling(tmp_path):
    yy, xx = np.mgrid[0:4, 0:5].astype(np.float32)
    geodata.write_geotiff(tmp_path / "d.tif", (10 * xx + yy)[:, :, None], (100.0, 105.0, 196.0, 200.0), 32610)
    r = geodata.read_geotiff(tmp_path / "d.tif")
    assert r.epsg == 32610 and r.extent == (100.0, 105.0, 196.0, 200.0) and r.data.shape == (4, 5, 1)
    # centre of cell (row 1, col 2) is (102.5, 198.5); halfway to the next column adds 5
    assert r.sample(np.array([102.5, 103.0, 99.0]), np.array([198.5, 198.5, 198.5])).tolist()[:2] == [21.0, 26.0]
    assert np.isnan(r.sample(np.array([99.0]), np.array([198.5]))[0])


def _nadir_rotation(frames, x, y, z):
    """Camera x along grid east, y along grid south, z down, in east/north/up axes."""
    m = frames.enu(x, y)
    p = frames.ecef([x, x + 1, x], [y, y, y + 1], [z, z, z])
    east, north = m @ (p[:, 1] - p[:, 0]), m @ (p[:, 2] - p[:, 0])
    east, north = east / np.linalg.norm(east), north / np.linalg.norm(north)
    return np.column_stack([east, -north, np.cross(east, -north)])


@pytest.fixture(scope="module")
def flight(tmp_path_factory):
    return make_flight(tmp_path_factory.mktemp("ortho"))


def make_flight(root: Path):
    """A synthetic flight with its true poses written as a Metashape result (as Studio's RGB
    result), and its DEM."""
    truth, tex, (tl, tt, g) = synth.make_textured_flight(root, rows=2, cols=3, height=40.0, spacing=(8.0, 6.0),
                                                         size=(400, 300), f_px=800.0, return_texture=True)
    out = root / "Metashape-Reference" / "RGB"
    out.mkdir(parents=True)
    frames = ortho.LocalFrames(UTM10)
    with open(out / ms.CAMERAS, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ms.CAMERA_COLUMNS)
        for name, x, y, z in truth:
            rot = _nadir_rotation(frames, x, y, z).ravel()
            w.writerow([name, name, 1, 1, 0.9, x, y, z, x, y, z, 0, 0, 0, *rot, 0])
    (out / "calibration-0.xml").write_text("<calibration><projection>frame</projection><width>400</width>"
                                           "<height>300</height><f>800</f></calibration>")
    (out / ms.RESULT).write_text(json.dumps({"label": "RGB", "georeferenced": True, "crs_name": "UTM 10N",
                                             "sensors": [{"label": "SynthCam", "width": 400, "height": 300}]}))
    e0, n0 = 491000.0, 5455000.0
    yy, xx = np.mgrid[0:200, 0:240]
    gx, gy = e0 - 20 + (xx + 0.5) * 0.25, n0 + 20 - (yy + 0.5) * 0.25
    geodata.write_geotiff(root / DEM, synth.terrain(gx, gy).astype(np.float32)[:, :, None],
                          (e0 - 20, e0 + 40, n0 - 30, n0 + 20), 32610)
    return root, out, truth, tex, (tl, tt, g)



def _truth_correlation(path, tex, geo):
    r = geodata.read_geotiff(path)
    tl, tt, g = geo
    rows, cols = r.data.shape[:2]
    x = r.extent[0] + (np.arange(cols) + 0.5) * r.resolution
    y = r.extent[3] - (np.arange(rows) + 0.5) * r.resolution_y
    gx, gy = np.meshgrid(x, y)
    ok = np.isfinite(r.data[:, :, 0])
    ti = np.clip(((gx - tl) / g).astype(int), 0, tex.shape[1] - 1)
    tj = np.clip(((tt - gy) / g).astype(int), 0, tex.shape[0] - 1)
    a, b = r.data[:, :, 0][ok], tex[tj, ti, 0][ok].astype(float)
    return np.corrcoef(a, b)[0, 1], ok.mean()


def test_orthorectify_synthetic_flight(flight):
    root, out, truth, tex, geo = flight
    s = ortho.OrthoSettings(dem=root / DEM, dem_label="DTM", resolution=0.05, resampling="Bilinear")
    res = ortho.orthorectify(out, root, UTM10, s)
    p = res.get("Studio ortho on DTM")
    assert p.kind == "ortho" and p.info["bands"] == ["RGB"] and p.info["images_used"] == len(truth)
    with_dem, covered = _truth_correlation(p.path(res.out_dir, "tif"), tex, geo)
    assert with_dem > 0.9 and covered > 0.6  # the grid is the padded footprint box

    # nearest nadir: the cell under each camera comes from that camera
    src = geodata.read_geotiff(p.path(res.out_dir, "source"))
    for k, (_, x, y, _) in enumerate(truth):
        assert src.sample(np.array([x]), np.array([y]))[0] == k + 1

    # A level plane ignores the relief (up to ±9 m from 40 m): relief displacement is not corrected
    flat = ortho.orthorectify(out, root, UTM10, ortho.OrthoSettings(dem_label="plane", height=0.0,
                                                                    resolution=0.05, resampling="Bilinear"))
    level, _ = _truth_correlation(flat.get("Studio ortho on plane").path(flat.out_dir, "tif"), tex, geo)
    assert level < with_dem - 0.3
    # seamline mismatch: features continue across the seams on the DEM, not on the plane
    assert p.info["seam_mismatch"]["points"] > 50 and p.info["seam_mismatch"]["median"] < 0.01
    assert flat.get("Studio ortho on plane").info["seam_mismatch"]["median"] > 0.1
    assert [q.name for q in ortho.read_studio(out).products] == ["Studio ortho on DTM", "Studio ortho on plane"]

    merged = ortho.merge_products(None, ortho.read_studio(out))
    assert merged.get("Studio ortho on DTM").path(merged.out_dir, "preview").is_file()


def test_orthorectify_refuses_local_frame_and_other_crs(flight, tmp_path):
    root, out, *_ = flight
    geodata.write_geotiff(tmp_path / "dem.tif", np.zeros((2, 2, 1), np.float32), (0.0, 2.0, 0.0, 2.0), 3005)
    with pytest.raises(ortho.OrthoError, match="EPSG:3005"):
        ortho.orthorectify(out, root, UTM10, ortho.OrthoSettings(dem=tmp_path / "dem.tif"))
    res = ms.read_result(out)
    res.info["georeferenced"] = False
    with pytest.raises(ortho.OrthoError, match="local frame"):
        ortho.cameras_from_metashape(res, root)


def test_resample_gray_bilinear_rgb_matches_preaveraged_gray():
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
    gray = rgb.mean(axis=2, dtype=np.float32)
    u = rng.uniform(0.0, 80.0, 2304)
    v = rng.uniform(0.0, 64.0, 2304)
    direct = ortho._resample_gray_bilinear(rgb, u, v)
    from_gray = ortho._resample_gray_bilinear(gray, u, v)
    np.testing.assert_allclose(direct, from_gray, rtol=0, atol=1e-5)
    # 1-channel 3D image matches 2D grayscale exactly
    np.testing.assert_array_equal(
        ortho._resample_gray_bilinear(gray[:, :, None], u, v), from_gray
    )


def test_distance_pruned_ortho_matches_exhaustive_projection_and_skips_far_cameras(flight, monkeypatch):
    root, out, _, _, _ = flight
    projected_counts: list[int] = []
    orig_proj = ortho.PosedCamera.to_pixels_world

    def counting_proj(self, px, py, pz, p_ecef=None):
        projected_counts.append(len(px))
        return orig_proj(self, px, py, pz, p_ecef)

    monkeypatch.setattr(ortho.PosedCamera, "to_pixels_world", counting_proj)
    s = ortho.OrthoSettings(dem=root / DEM, dem_label="DTM_pruned", resolution=0.05, resampling="Bilinear")
    res = ortho.orthorectify(out, root, UTM10, s)
    p = res.get("Studio ortho on DTM_pruned")
    src = geodata.read_geotiff(p.path(res.out_dir, "source")).data[:, :, 0].astype(np.int32)
    tif = geodata.read_geotiff(p.path(res.out_dir, "tif"))
    # Compute the exact exhaustive projection count across the same tiles and verify bit-identical camera selection.
    cams, _ = ortho.cameras_from_metashape(ms.read_result(out), root)
    frames = ortho.LocalFrames(UTM10)
    dem = geodata.read_geotiff(root / DEM, geodata.DEM_NODATA)
    ground = float(np.nanmedian(dem.data))
    for c in cams:
        c.prepare(frames)
        c.footprint(ground)
    rows, cols = src.shape
    exhaustive_proj = 0
    for r0 in range(0, rows, ortho.TILE):
        for c0 in range(0, cols, ortho.TILE):
            r1, c1 = min(r0 + ortho.TILE, rows), min(c0 + ortho.TILE, cols)
            x = tif.extent[0] + (np.arange(c0, c1) + 0.5) * tif.resolution
            y = tif.extent[3] - (np.arange(r0, r1) + 0.5) * tif.resolution_y
            gx, gy = np.meshgrid(x, y)
            ok = np.isfinite(dem.sample(gx.ravel(), gy.ravel()))
            if not ok.any():
                continue
            tb = (x[0], x[-1], y[-1], y[0])
            n_overlap = sum(
                1 for c in cams
                if not (c.bbox[0] > tb[1] or c.bbox[1] < tb[0] or c.bbox[2] > tb[3] or c.bbox[3] < tb[2])
            )
            exhaustive_proj += int(ok.sum()) * n_overlap
    tile_projections = sum(n for n in projected_counts if n != 48 * 48)
    assert tile_projections < exhaustive_proj * 0.6

    xs = tif.extent[0] + (np.arange(cols) + 0.5) * tif.resolution
    ys = tif.extent[3] - (np.arange(rows) + 0.5) * tif.resolution_y
    gx, gy = np.meshgrid(xs, ys)
    mask = src > 0
    px, py = gx[mask], gy[mask]
    pz = dem.sample(px, py)
    p_ecef = frames.ecef(px, py, pz)
    best = np.full(len(px), np.inf)
    expected = np.full(len(px), -1, dtype=np.int32)
    for k, c in enumerate(cams):
        u, v = orig_proj(c, px, py, pz, p_ecef)
        inside = (u >= 0) & (u < c.cal.width) & (v >= 0) & (v < c.cal.height)
        d = (px - c.centre[0]) ** 2 + (py - c.centre[1]) ** 2
        cand = inside & (d < best)
        best[cand] = d[cand]
        expected[cand] = k + 1
    np.testing.assert_array_equal(src[mask], expected)


def test_parallel_two_pass_ortho_byte_identical_to_serial(flight):
    root, out, truth, _, _ = flight
    s_serial = ortho.OrthoSettings(
        dem=root / DEM, dem_label="DTM_serial", resolution=0.05, resampling="Bilinear", workers=1,
    )
    s_par = ortho.OrthoSettings(
        dem=root / DEM, dem_label="DTM_par", resolution=0.05, resampling="Bilinear", workers=2,
    )
    res_s = ortho.orthorectify(out, root, UTM10, s_serial)
    res_p = ortho.orthorectify(out, root, UTM10, s_par)
    ps = res_s.get("Studio ortho on DTM_serial")
    pp = res_p.get("Studio ortho on DTM_par")

    assert pp.path(res_p.out_dir, "tif").read_bytes() == ps.path(res_s.out_dir, "tif").read_bytes()
    assert pp.path(res_p.out_dir, "source").read_bytes() == ps.path(res_s.out_dir, "source").read_bytes()
    assert pp.path(res_p.out_dir, "seams").read_text() == ps.path(res_s.out_dir, "seams").read_text()
    assert pp.info["seam_mismatch"] == ps.info["seam_mismatch"]
    assert pp.info["coverage"] == ps.info["coverage"]
    assert pp.info["images_used"] == ps.info["images_used"]

    # Also verify parity when occlusion_check, color_balance, and Draw Patch overrides are active.
    patch = ortho.OrthoPatch(
        polygon=((491000.0, 5454998.0), (491006.0, 5454998.0), (491006.0, 5455004.0), (491000.0, 5455004.0)),
        camera_name=truth[0][0],
    )
    s_adv_s = ortho.OrthoSettings(
        dem=root / DEM, dem_label="DTM_adv_s", resolution=0.1, resampling="Bilinear",
        occlusion_check=True, color_balance=True, patches=[patch], workers=1,
    )
    s_adv_p = ortho.OrthoSettings(
        dem=root / DEM, dem_label="DTM_adv_p", resolution=0.1, resampling="Bilinear",
        occlusion_check=True, color_balance=True, patches=[patch], workers=2,
    )
    ra_s = ortho.orthorectify(out, root, UTM10, s_adv_s)
    ra_p = ortho.orthorectify(out, root, UTM10, s_adv_p)
    pa_s = ra_s.get("Studio ortho on DTM_adv_s")
    pa_p = ra_p.get("Studio ortho on DTM_adv_p")
    assert pa_p.path(ra_p.out_dir, "tif").read_bytes() == pa_s.path(ra_s.out_dir, "tif").read_bytes()
    assert pa_p.path(ra_p.out_dir, "source").read_bytes() == pa_s.path(ra_s.out_dir, "source").read_bytes()


def test_parallel_two_pass_ortho_cancellation(flight):
    root, out, *_ = flight
    s = ortho.OrthoSettings(
        dem=root / DEM, dem_label="DTM_cancel", resolution=0.05, resampling="Bilinear", workers=2,
    )
    with pytest.raises(ortho.OrthoError, match="Cancelled"):
        ortho.orthorectify(out, root, UTM10, s, cancelled=lambda: True)

