import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from matplotlib import colormaps
from PIL import Image
from pyproj import CRS

from mmvii_studio import geodata
from mmvii_studio import lens as lensmod
from mmvii_studio import metashape as ms
from mmvii_studio.bands import group_captures
from mmvii_studio.exif import ImageInfo

FAKE = [sys.executable, str(Path(__file__).with_name("fake_metashape.py"))]

# Trimmed from a MicaSense RedEdge-M band 4 (NIR) image
MICASENSE_XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description xmlns:Camera="http://pix4d.com/camera/1.0/" Camera:BandName="NIR"
 Camera:CentralWavelength="840" Camera:WavelengthFWHM="40" Camera:PrincipalPoint="2.4,1.8"
 Camera:PerspectiveFocalLength="5.4" Camera:RigCameraIndex="3">
<Camera:PerspectiveDistortion><rdf:Seq><rdf:li>-0.1</rdf:li><rdf:li>0.2</rdf:li><rdf:li>-0.05</rdf:li>
<rdf:li>0.001</rdf:li><rdf:li>-0.002</rdf:li></rdf:Seq></Camera:PerspectiveDistortion>
</rdf:Description></rdf:RDF></x:xmpmeta>"""

DJI_XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" xmlns:Camera="http://pix4d.com/camera/1.0/"
 drone-dji:DewarpData="2022-06-08;1400.0,1402.0,10.0,-6.0,-0.05,0.01,0.0005,-0.0003,-0.002"
 drone-dji:CalibratedOpticalCenterX="1296.0" drone-dji:CalibratedOpticalCenterY="972.0"
 Camera:BandName="Red" Camera:CentralWavelength="650" Camera:WavelengthFWHM="16"/>
</rdf:RDF></x:xmpmeta>"""

CALIB_XML = """<?xml version="1.0" encoding="UTF-8"?>
<calibration><projection>frame</projection><width>1280</width><height>960</height>
<f>1475.2</f><cx>-3.1</cx><cy>4.2</cy><k1>-0.098</k1><k2>0.19</k2><k3>-0.04</k3>
<p1>-0.0019</p1><p2>0.0011</p2><date>2026-10-20T10:00:00Z</date></calibration>"""


def tif_with_xmp(path: Path, xmp: str, size=(1280, 960)):
    Image.new("L", size).save(path, tiffinfo={700: xmp.encode()})
    return path


# ---------------- lens ----------------

def test_micasense_lens_from_xmp(tmp_path):
    path = tif_with_xmp(tmp_path / "IMG_0001_4.tif", MICASENSE_XMP)
    info = lensmod.read_lens(path, focal_mm=5.5, pixel_mm=0.00375, band="NIR", band_index=4)
    assert (info.wavelength_nm, info.fwhm_nm, info.wavelength_source) == (840, 40, "image XMP")
    f = info.factory
    assert f.source == "MicaSense XMP" and f.f == pytest.approx(1440)  # 5.4 mm / 3.75 µm
    assert (f.cx, f.cy) == pytest.approx((0, 0))  # 2.4 mm, 1.8 mm = the image centre
    assert (f.k1, f.k2, f.k3, f.p1, f.p2) == (-0.1, 0.2, -0.05, 0.001, -0.002)
    assert info.focal_px == f.f  # the factory calibration wins over EXIF
    assert info.sensor_mm == pytest.approx((4.8, 3.6))


def test_rededge_band_table_when_xmp_has_no_wavelength(tmp_path):
    path = tif_with_xmp(tmp_path / "IMG_0001_1.tif", "<x:xmpmeta/>")
    info = lensmod.read_lens(path, focal_mm=5.5, pixel_mm=0.00375, band="Blue", band_index=1)
    assert (info.wavelength_nm, info.fwhm_nm) == (475, 20) and "book" in info.wavelength_source
    assert info.factory is None and info.focal_px == pytest.approx(5.5 / 0.00375)


def test_dji_dewarp_data(tmp_path):
    path = tif_with_xmp(tmp_path / "DJI_0010_MS_R.TIF", DJI_XMP, size=(2592, 1944))
    info = lensmod.read_lens(path, band="Red")
    c = info.factory
    assert c.source == "DJI DewarpData" and c.f == pytest.approx(1401) and c.b1 == pytest.approx(-2)
    assert (c.cx, c.cy) == pytest.approx((10, -6))  # optical centre is the image centre here
    assert (c.k1, c.k2, c.k3, c.p1, c.p2) == (-0.05, 0.01, -0.002, 0.0005, -0.0003)


def test_coverage_numbers():
    info = lensmod.LensInfo(1280, 960, focal_mm=5.5, pixel_mm=0.00375)
    h, v, d = info.fov_deg()
    assert h == pytest.approx(math.degrees(2 * math.atan(640 / (5.5 / 0.00375))))
    assert d > h > v
    assert info.gsd_m(120) == pytest.approx(120 * 0.00375 / 5.5)  # 8.2 cm at 120 m, as MicaSense quotes
    w, hh = info.footprint_m(120)
    assert w == pytest.approx(1280 * info.gsd_m(120)) and hh == pytest.approx(960 * info.gsd_m(120))
    assert info.gsd_m(0) is None and lensmod.LensInfo(100, 100).fov_deg() is None


def test_metashape_calibration_and_matching(tmp_path):
    (tmp_path / "calibration-0.xml").write_text(CALIB_XML)
    c = lensmod.read_metashape_calibration(tmp_path / "calibration-0.xml")
    assert (c.width, c.height, c.f, c.cx, c.k1, c.p2) == (1280, 960, 1475.2, -3.1, -0.098, 0.0011)
    assert c.radial_px(0) == 0
    r = 800.0
    rho2 = (r / c.f) ** 2
    assert c.radial_px(r) == pytest.approx(r * (c.k1 * rho2 + c.k2 * rho2 ** 2 + c.k3 * rho2 ** 3))
    sensors = lensmod.calibration_files(tmp_path, [{"label": "RedEdge-M (5.5mm)", "width": 1280, "height": 960,
                                                    "bands": ["NIR"]}, {"label": "other", "width": 10, "height": 10}])
    assert len(sensors) == 1  # calibration-1.xml does not exist
    assert lensmod.match_sensor(sensors, "NIR", 1280, 960) == tmp_path / "calibration-0.xml"
    assert lensmod.match_sensor(sensors, "Blue", 1280, 960) == tmp_path / "calibration-0.xml"  # only one that size
    assert lensmod.match_sensor(sensors, "NIR", 640, 480) is None
    rows = lensmod.param_rows([c])
    assert rows[0] == ["f", 1475.2] and [r[0] for r in rows] == lensmod.PARAMS


def test_cameras_summary_has_example_and_heights(tmp_path):
    from mmvii_studio.project import Project
    ims = [ImageInfo(f"IMG_{k:04d}_1.tif", 1280, 960, alt=a) for k, a in enumerate([20.0, 95.0, 96.0, 97.0])]
    row, = Project(tmp_path, images=ims).cameras_summary()
    assert row["example"] == "IMG_0000_1.tif" and row["count"] == 4
    assert row["alt_span"] == pytest.approx(96.0 - 20.0) and row["rel_alt"] is None


# ---------------- multispectral rig ----------------

def captures(n=3, bands=("Blue", "Green", "Red", "NIR", "RedEdge"), drop=None):
    ims = [ImageInfo(f"0000SET/IMG_{c:04d}_{k + 1}.tif") for c in range(n) for k in range(len(bands))]
    if drop:
        ims = [im for im in ims if im.path != drop]
    return group_captures(ims)


def test_rig_bands_and_images():
    assert ms.rig_bands(["RGB", "Green", "Red", "RedEdge", "NIR"]) == ["Green", "Red", "RedEdge", "NIR"]
    assert ms.rig_bands(["RGB"]) == [] and ms.rig_bands(["RGB", "NIR"]) == []
    rig = ms.rig_bands(["Blue", "Green", "Red", "NIR", "RedEdge"])
    assert rig == ["Blue", "Green", "Red", "RedEdge", "NIR"]  # B4 = RedEdge, B5 = NIR
    paths, groups, skipped = ms.rig_images(captures(drop="0000SET/IMG_0001_3.tif"), rig)
    assert skipped == ["0000SET/IMG_0001"] and groups == [5, 5]
    assert paths[:5] == [f"0000SET/IMG_0000_{k}.tif" for k in (1, 2, 3, 5, 4)]


def test_align_rig_job(tmp_path):
    rig = ["Blue", "Green", "Red", "RedEdge", "NIR"]
    paths, _, _ = ms.rig_images(captures(), rig)
    res = ms.align(tmp_path, paths, CRS.from_epsg(32610), tmp_path / "out", label=ms.MULTISPECTRAL, rig=rig, exe=FAKE)
    assert res.info["bands"] == rig and res.info["filegroups"] == [5, 5, 5]
    with pytest.raises(ValueError, match="complete captures"):
        ms.align(tmp_path, paths[:-1], CRS.from_epsg(32610), tmp_path / "out", rig=rig, exe=FAKE)


# ---------------- products ----------------

def test_product_settings_follow_the_book():
    j = ms.ProductSettings().to_job()
    assert j["downscale"] == 2 and j["filter_mode"] == "MildFiltering"
    assert j["dsm"] and j["orthomosaic"] and j["export_las"] and not j["dtm"]


def test_products_need_an_alignment(tmp_path):
    with pytest.raises(FileNotFoundError, match="align the photos first"):
        ms.build_products(tmp_path, exe=FAKE)


def test_build_products_and_read_previews(tmp_path):
    rig = ["Blue", "Green", "Red", "RedEdge", "NIR"]
    paths, _, _ = ms.rig_images(captures(), rig)
    ms.align(tmp_path, paths, CRS.from_epsg(32610), tmp_path / "ms", label=ms.MULTISPECTRAL, rig=rig, exe=FAKE)
    res = ms.build_products(tmp_path / "ms", ms.ProductSettings(dtm=True), bands=rig, exe=FAKE)
    assert res.out_dir == tmp_path / "ms" / "Products" and ms.has_products(res.out_dir)
    assert res.info["settings"]["dtm"] and [p.name for p in res.products] == ["Point cloud", "DSM", "Orthomosaic"]
    assert (tmp_path / "ms" / "result.json").is_file()  # the alignment's result is left alone

    dsm = geodata.read_geotiff(res.get("DSM").path(res.out_dir, "preview"), geodata.DEM_NODATA)
    assert dsm.data.shape == (20, 30, 1) and dsm.extent == (491000.0, 491015.0, 5455000.0, 5455010.0)
    assert np.isnan(dsm.data[0, 0, 0]) and dsm.data[1, 1, 0] == pytest.approx(50.15)
    assert dsm.resolution == 0.5

    ortho = geodata.read_geotiff(res.get("Orthomosaic").path(res.out_dir, "preview"))
    assert ortho.data.shape == (20, 30, 5)  # alpha dropped
    assert np.isnan(ortho.data[:, 0]).all() and ortho.data[0, 1, 4] == 5000
    v = geodata.ndvi(ortho.data[:, :, 4], ortho.data[:, :, 2])
    assert v[0, 1] == pytest.approx((5000 - 3000) / 8000)

    from mmvii_studio.gui.products_view import display_modes
    modes = display_modes(res.get("Orthomosaic"))
    assert modes[:5] == [
        "Natural colour (R, G, B)", "Colour infrared (NIR, R, G)",
        "NDVI (from preview)", "NDRE (from preview)", "GNDVI (from preview)",
    ]
    assert modes[5:] == rig and display_modes(res.get("DSM"))[0] == "Elevation with hillshade"

    pc = geodata.read_ply(res.get("Point cloud").path(res.out_dir, "ply"))
    assert pc.total == 100 and pc.xyz[3].tolist() == [491003.0, 5455000.0, 50.0]
    assert pc.colour_props() == ["blue", "green", "red", "color", "color_2"]
    rgb, how = geodata.cloud_colours(pc, rig)
    assert rgb.shape == (100, 3) and "NDVI" in how
    v = (5000 - 3000) / 8000  # NIR is the 5th band, red the 3rd
    assert np.allclose(rgb[0], colormaps["RdYlGn"]((v + 1) / 2)[:3])
    sub = geodata.read_ply(res.get("Point cloud").path(res.out_dir, "ply"), max_points=10)
    assert len(sub.xyz) == 10 and sub.total == 100


def test_rgb_cloud_colours_and_ascii_ply(tmp_path):
    (tmp_path / "a.ply").write_text("ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\n"
                                    "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
                                    "end_header\n0 0 0 255 0 0\n1 2 3 0 0 255\n")
    pc = geodata.read_ply(tmp_path / "a.ply")
    rgb, how = geodata.cloud_colours(pc, [])
    assert how == "natural colour" and rgb.tolist() == [[1, 0, 0], [0, 0, 1]]


def test_hillshade_flat_and_slope():
    flat = geodata.hillshade(np.zeros((5, 5)), 1.0)
    assert np.allclose(flat, math.sin(math.radians(45)))
    ramp = geodata.hillshade(np.tile(np.arange(5.0), (5, 1)), 1.0)  # rises to the east: faces west, lit
    assert ramp.mean() > flat.mean()


def test_products_script_is_python39():
    ast.parse((ms.JOBS / "products.py").read_text(encoding="utf-8"), feature_version=(3, 9))
