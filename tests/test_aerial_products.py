"""Exercise aerial product checks without downloading the sample or invoking MMVII."""
from pathlib import Path

import numpy as np
import pytest
import tifffile
from pyproj import CRS

from mmvii_studio import dense, geodata, lens, mmvii_ori, tiepoints


@pytest.fixture
def products(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import check_aerial_products
    return check_aerial_products


def test_median_surface_keeps_colour_and_rejects_sparse_cells(products):
    xyz = np.array([[414000.1, 6634000.1, h] for h in (80., 62., 61.)] +
                   [[414001., 6634000., 10.]])
    colours = np.arange(12, dtype=np.uint8).reshape(4, 3)
    points, rgb = products.median_cells(xyz, colours)
    np.testing.assert_array_equal(points, xyz[1:2])
    np.testing.assert_array_equal(rgb, colours[1:2])
    with pytest.raises(ValueError, match="supported"):
        products.median_cells(xyz[:2], colours[:2])


def test_dsm_nodata_grid_and_shift_detection(products, tmp_path):
    cloud = geodata.PointCloud(np.array([[0.2, 1.2, 3.], [1.2, 0.2, 7.]]), {}, 2)
    dense.build_dem_from_cloud(cloud, tmp_path, CRS.from_epsg(32636),
                               dense.DemConfig(resolution=0.5, interpolate=False))
    for name in ("dsm.tif", "dsm_preview.tif"):
        with tifffile.TiffFile(tmp_path / name) as tif:
            assert float(tif.pages[0].tags[42113].value) == geodata.DEM_NODATA
        raster = geodata.read_geotiff(tmp_path / name, geodata.DEM_NODATA)
        assert products.check_grid(raster, 0.5, (0, 1.5, 0, 1.5)).sum() == 2
        with pytest.raises(ValueError, match="extent"):
            products.check_grid(raster, 0.5, (1, 2.5, 0, 1.5))


def test_pinned_patch_recovers_signed_pixel_shift(products, tmp_path):
    cv = pytest.importorskip("cv2")
    # Identity projection on a flat plane with one photo pixel per map pixel.
    cal = lens.Calibration("test", 128, 128, 160)
    pose = mmvii_ori.MMVIICameraPose("frame.png", "c", (0., 0., 10.), np.diag([1., -1., -1.]))
    ori = mmvii_ori.MMVIIOrientation("Grid", tmp_path, [pose], {"c": cal})
    track = tiepoints.TiePointTrack(7, [(pose.image, 64., 64.)])
    image = np.random.default_rng(7).integers(0, 255, (128, 128), dtype=np.uint8)
    assert cv.imwrite(str(tmp_path / pose.image), image)
    shifted = np.roll(image, (2, 3), axis=(0, 1))
    raster = geodata.Raster(np.repeat(shifted[:, :, None], 3, axis=2).astype(float),
                            (-4.03125, 3.96875, -3.96875, 4.03125), 32636)
    ref = np.zeros(3)
    result = products.target_offset(tmp_path, ori, raster, track, ref)
    assert result["east_error_m"] == 3 * products.PIXEL
    assert result["north_error_m"] == -2 * products.PIXEL
    raster.data[64, 64] = np.nan
    with pytest.raises(ValueError, match="coverage"):
        products.target_offset(tmp_path, ori, raster, track, ref)


def test_sharded_median_cells_matches_monolithic_bit_for_bit(products, tmp_path):
    rng = np.random.default_rng(123)
    pairs_xyz = []
    pairs_rgb = []
    # Include multi-pair overlap, sparse cells (<3 pts), negative coords, and exact equal-Z ties.
    for p in range(6):
        n = 400
        xs = rng.choice([-12.2, -1.7, 0.2, 414000.1, 414000.6, 414001.1, 414009.3], size=n)
        ys = rng.choice([-5.4, 0.1, 6634000.2, 6634000.7, 6634001.2], size=n)
        zs = rng.choice([50.0, 50.0, 61.25, 62.5, 62.5, 70.0], size=n)
        xyz = np.column_stack([xs, ys, zs]).astype(np.float64)
        rgb = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        pairs_xyz.append(xyz)
        pairs_rgb.append(rgb)

    ref_xyz, ref_rgb = products.median_cells(np.vstack(pairs_xyz), np.vstack(pairs_rgb))

    for n_shards in (7, 16):
        shard_dir = tmp_path / f"shards_{n_shards}"
        shard_dir.mkdir()
        for pair_idx, (xyz_p, rgb_p) in enumerate(zip(pairs_xyz, pairs_rgb)):
            products.shard_pair_points(pair_idx, xyz_p, rgb_p, shard_dir, n_shards)
        got_xyz, got_rgb = products.reduce_sharded_median_cells(
            shard_dir, n_shards, len(pairs_xyz), delete_shards=True
        )
        np.testing.assert_array_equal(got_xyz, ref_xyz)
        np.testing.assert_array_equal(got_rgb, ref_rgb)
        assert list(shard_dir.iterdir()) == []


def test_verify_ply_streaming_and_iter_ply_xyz(products, tmp_path):
    rng = np.random.default_rng(9)
    xyz = rng.uniform(-100.0, 100.0, (123, 3)).astype(np.float64)
    rgb = rng.integers(0, 256, (123, 3), dtype=np.uint8)
    ply = tmp_path / "dense.ply"
    geodata.write_ply(ply, xyz, dict(zip(("red", "green", "blue"), rgb.T)))

    products.verify_ply_streaming(ply, xyz, rgb, chunk_size=17)
    n, chunks = products._iter_ply_xyz(ply, chunk_size=17)
    assert n == 123
    np.testing.assert_array_equal(np.vstack(list(chunks)), xyz)

    bad_rgb = rgb.copy()
    bad_rgb[50, 1] ^= 1
    with pytest.raises(AssertionError):
        products.verify_ply_streaming(ply, xyz, bad_rgb, chunk_size=17)


def test_streaming_ortho_source_verify_and_windowed_target_offset(products, tmp_path):
    cv = pytest.importorskip("cv2")
    # Non-tile-multiple raster (300 x 310 with tile=256) exercises both interior and edge tiles.
    rows, cols = 300, 310
    left, top = 414000.0, 6635000.0
    extent = (left, left + cols * products.PIXEL, top - rows * products.PIXEL, top)
    rng = np.random.default_rng(11)
    img = rng.integers(0, 256, (rows, cols, 3), dtype=np.uint8)
    src = np.zeros((rows, cols), dtype=np.uint16)
    src[10:290, 15:295] = 1
    src[150:290, 150:295] = 2
    covered = src > 0

    ortho_tif = tmp_path / "ortho_dsm.tif"
    source_tif = tmp_path / "source_dsm.tif"
    geodata.write_geotiff(ortho_tif, img, extent, products.EPSG, alpha=covered, tile=256)
    geodata.write_geotiff(source_tif, src, extent, products.EPSG, tile=256)

    cov_frac, cams_used = products._verify_ortho_and_source_streaming(ortho_tif, source_tif, extent, max_camera_id=4)
    assert cov_frac == pytest.approx(float(covered.mean()))
    assert cams_used == 2

    # Disagreeing source/alpha must fail.
    bad_src = src.copy()
    bad_src[20, 20] = 0
    bad_source_tif = tmp_path / "source_bad.tif"
    geodata.write_geotiff(bad_source_tif, bad_src, extent, products.EPSG, tile=256)
    with pytest.raises(ValueError, match="disagree"):
        products._verify_ortho_and_source_streaming(ortho_tif, bad_source_tif, extent, max_camera_id=4)

    # Windowed target_offset from TIFF Path must match in-memory Raster exactly.
    cal = lens.Calibration("test", 128, 128, 160)
    cx = left + 160.5 * products.PIXEL
    cy = top - 150.5 * products.PIXEL
    pose = mmvii_ori.MMVIICameraPose("frame.png", "c", (cx, cy, 10.0), np.diag([1., -1., -1.]))
    ori = mmvii_ori.MMVIIOrientation("Grid", tmp_path, [pose], {"c": cal})
    track = tiepoints.TiePointTrack(7, [(pose.image, 64., 64.)])
    gray_patch = cv.cvtColor(img[150 - 64:150 + 64, 160 - 64:160 + 64], cv.COLOR_RGB2GRAY)
    assert cv.imwrite(str(tmp_path / pose.image), np.roll(gray_patch, (-2, -3), axis=(0, 1)))
    ref = np.array([cx, cy, 0.0])

    full_raster = geodata.read_geotiff(ortho_tif)
    res_mem = products.target_offset(tmp_path, ori, full_raster, track, ref)
    res_win = products.target_offset(tmp_path, ori, ortho_tif, track, ref)
    assert res_win == res_mem
    assert res_win["east_error_m"] == pytest.approx(3 * products.PIXEL)
    assert res_win["north_error_m"] == pytest.approx(-2 * products.PIXEL)


def test_stereo_pair_handles_opencv5_translation_shape(products, tmp_path):
    cv = pytest.importorskip("cv2")
    # Synthetic nadir stereo pair 165 m above a textured plane (quarter-res 160 x 120).
    w, h = 640, 480
    cal = lens.Calibration("cam", w, h, 800.0)
    rng = np.random.default_rng(5)
    base_tex = rng.integers(20, 235, (h, w + 120, 3), dtype=np.uint8)
    base_tex = cv.GaussianBlur(base_tex, (5, 5), 1.0)
    # 20 px disparity at full-res -> 5 px at quarter-res (~165 m depth with baseline = 20*165/800 = 4.125 m;
    # use larger baseline 12 m -> 58 px full-res -> ~14.5 px quarter-res).
    shift_px = 56
    left_img = base_tex[:, :w]
    right_img = base_tex[:, shift_px:shift_px + w]
    assert cv.imwrite(str(tmp_path / "left.jpg"), left_img)
    assert cv.imwrite(str(tmp_path / "right.jpg"), right_img)

    baseline = shift_px * 165.0 / cal.f
    rot = np.diag([1.0, -1.0, -1.0])
    p1 = mmvii_ori.MMVIICameraPose("left.jpg", "cam", (414200.0, 6634700.0, 225.0), rot)
    p2 = mmvii_ori.MMVIICameraPose("right.jpg", "cam", (414200.0 + baseline, 6634700.0, 225.0), rot)
    xyz, rgb = products.stereo_pair(tmp_path, p1, p2, cal)
    assert len(xyz) > 500
    assert xyz.shape[1] == 3 and np.isfinite(xyz).all()
    assert rgb.shape == (len(xyz), 3) and rgb.dtype == np.uint8
    assert float(np.median(xyz[:, 2])) == pytest.approx(60.0, abs=2.5)
