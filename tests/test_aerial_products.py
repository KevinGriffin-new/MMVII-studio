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
