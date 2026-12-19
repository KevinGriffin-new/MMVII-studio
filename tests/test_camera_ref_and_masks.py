"""Tests for Phase 8A: Camera Reference CSV + GNSS antenna offset & Background Image Masks."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pyproj import CRS, Transformer

from mmvii_studio import camera_ref as camref
from mmvii_studio import masks as masksmod
from mmvii_studio import tiepoints as tpmod
from mmvii_studio.exif import ImageInfo
from mmvii_studio.project import Project


def test_gnss_offset_rotation_geometry():
    # Antenna mounted 0.50m forward (+dy) and 0.25m above (+dz) camera optical center
    off = camref.GnssOffset(dx_m=0.0, dy_m=0.50, dz_m=0.25)

    # Heading North (yaw=0): antenna is 0.50m North, 0.25m Up -> camera center is -0.50m North, -0.25m Up
    dE, dN, dU = camref.gnss_to_camera_enu_delta(off, yaw_deg=0.0)
    assert dE == pytest.approx(0.0, abs=1e-9)
    assert dN == pytest.approx(-0.50, abs=1e-9)
    assert dU == pytest.approx(-0.25, abs=1e-9)

    # Heading East (yaw=90° clockwise from North): antenna is 0.50m East -> camera center is -0.50m East
    dE, dN, dU = camref.gnss_to_camera_enu_delta(off, yaw_deg=90.0)
    assert dE == pytest.approx(-0.50, abs=1e-9)
    assert dN == pytest.approx(0.0, abs=1e-9)
    assert dU == pytest.approx(-0.25, abs=1e-9)

    # Zero offset produces exact zeros
    assert camref.gnss_to_camera_enu_delta(camref.GnssOffset(), yaw_deg=45.0) == (0.0, 0.0, 0.0)


def test_camera_csv_parse_apply_gnss_and_roundtrip_export(tmp_path: Path):
    csv_text = """# Agisoft-style aerial camera reference CSV
label,easting,northing,altitude,yaw,pitch,roll,sigma_xy,sigma_z
IMG_0001.JPG,500010.0,5455020.0,150.25,0.0,0.0,0.0,0.02,0.04
IMG_0002,500030.0,5455020.0,150.25,90.0,0.0,0.0,0.02,0.04
IMG_MISSING.JPG,500050.0,5455020.0,150.25,0.0,0.0,0.0,0.02,0.04
"""
    refs, warns = camref.parse_camera_csv(csv_text)
    assert len(refs) == 3 and not warns
    assert refs[0].name == "IMG_0001.JPG"
    assert refs[1].yaw == pytest.approx(90.0)
    assert refs[0].sigma_xy == pytest.approx(0.02) and refs[0].sigma_z == pytest.approx(0.04)

    imgs = [
        ImageInfo(path="subdir/IMG_0001.jpg", width=100, height=100),
        ImageInfo(path="IMG_0002.jpg", width=100, height=100),
        ImageInfo(path="IMG_0003.jpg", width=100, height=100),
    ]
    proj = Project(root=tmp_path, crs="EPSG:32610", images=imgs)
    off = camref.GnssOffset(dx_m=0.0, dy_m=1.0, dz_m=0.25)
    summary = camref.apply_camera_refs_to_project(proj, refs, src_crs="EPSG:32610", gnss_offset=off, save=True)
    assert summary.matched == 2
    assert summary.unmatched_refs == ["IMG_MISSING.JPG"]
    assert summary.unmatched_images == ["IMG_0003.jpg"]

    # Reload project from studio.json and verify transformed UTM coordinates & persisted YPR/sigma
    reloaded = Project.open(tmp_path)
    to_utm = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_epsg(32610), always_xy=True)

    im1 = reloaded.images[0]
    e1, n1 = to_utm.transform(im1.lon, im1.lat)
    assert e1 == pytest.approx(500010.0, abs=1e-3)
    assert n1 == pytest.approx(5455019.0, abs=1e-3)  # shifted -1.0m North
    assert im1.alt == pytest.approx(150.0, abs=1e-6)  # shifted -0.25m Up
    assert im1.sigma_xy == pytest.approx(0.02)

    im2 = reloaded.images[1]
    e2, n2 = to_utm.transform(im2.lon, im2.lat)
    assert e2 == pytest.approx(500029.0, abs=1e-3)  # yaw=90° shifted -1.0m East
    assert n2 == pytest.approx(5455020.0, abs=1e-3)
    assert im2.yaw == pytest.approx(90.0)

    # Roundtrip export CSV + MMVII camera center file
    out_csv = camref.export_camera_refs_csv(reloaded, tmp_path / "exported_cams.csv", dst_crs="EPSG:32610")
    refs2, _ = camref.read_camera_csv(out_csv)
    assert len(refs2) == 2
    assert refs2[0].y == pytest.approx(5455019.0, abs=1e-2)

    mmvii_txt = tmp_path / "cams_mmvii.txt"
    fmt = camref.write_mmvii_camera_centers(refs2, mmvii_txt)
    assert fmt == "NXYZSxyz"
    assert "IMG_0001.jpg" in mmvii_txt.read_text(encoding="utf-8")


def test_camera_csv_geographic_gnss_offset(tmp_path: Path):
    imgs = [ImageInfo(path="A.jpg", width=100, height=100)]
    proj = Project(root=tmp_path, images=imgs)
    refs = [camref.CameraRef("A.jpg", -123.0, 49.25, 100.5, yaw=0.0)]
    camref.apply_camera_refs_to_project(
        proj, refs, src_crs="EPSG:4326", gnss_offset=camref.GnssOffset(0.0, 11.12, 0.5), save=False,
    )
    assert proj.images[0].alt == pytest.approx(100.0, abs=1e-6)
    # 11.12 m south ≈ -0.0001 deg latitude
    assert proj.images[0].lat == pytest.approx(49.25 - 0.0001, abs=1e-5)


def test_background_difference_masking_and_tiepoint_filtering(tmp_path: Path):
    # Synthetic turntable studio scene: uniform light-gray backdrop (200, 200, 200)
    h, w = 120, 160
    bg = np.full((h, w, 3), (200, 200, 200), dtype=np.uint8)
    fg = bg.copy()
    # Cast a soft shadow on the backdrop (brightness 0.8x = 160, same gray chromaticity)
    fg[75:110, 20:60] = (160, 160, 160)
    # Place a colored statue/object in the center (reddish-brown)
    fg[30:85, 65:115] = (145, 75, 55)
    # Inject a 1px dust speck in the background
    fg[10, 10] = (10, 240, 10)

    Image.fromarray(bg, "RGB").save(tmp_path / "BG_empty.png")
    Image.fromarray(fg, "RGB").save(tmp_path / "TURN_0001.png")
    Image.fromarray(fg, "RGB").save(tmp_path / "TURN_0002.png")

    cfg = masksmod.BackgroundMaskConfig(
        tolerance=28.0,
        shadow_tolerant=True,
        morph_open_px=2,
        morph_close_px=2,
        keep_largest_component=True,
    )
    stats = masksmod.generate_masks_from_background_batch(
        tmp_path, ["BG_empty.png", "TURN_0001.png", "TURN_0002.png"], tmp_path / "BG_empty.png", cfg,
    )
    assert len(stats) == 2  # skipped BG_empty.png itself

    store = masksmod.MaskStore(tmp_path)
    m1 = store.get_mask("TURN_0001.png")
    assert m1 is not None and m1.shape == (h, w)
    # Object interior is kept (True)
    assert bool(m1[55, 90]) is True
    # Background, cast shadow, and isolated 1px speck are masked out (False)
    assert bool(m1[10, 10]) is False
    assert bool(m1[90, 40]) is False
    assert bool(m1[5, 140]) is False

    # Filter keypoints & tie points using saved masks
    uv = np.array([[90.0, 55.0], [40.0, 90.0], [10.0, 10.0]])
    keep = masksmod.filter_keypoints_with_mask(uv, m1)
    assert keep.tolist() == [True, False, False]

    tp_set = tpmod.TiePointSet("TurnTP", tracks=[
        tpmod.TiePointTrack(1, [("TURN_0001.png", 90.0, 55.0), ("TURN_0002.png", 91.0, 55.0)]),  # foreground
        tpmod.TiePointTrack(2, [("TURN_0001.png", 40.0, 90.0), ("TURN_0002.png", 40.0, 90.0)]),  # shadow/bg
    ])
    filtered, fstats = masksmod.filter_tiepoints_with_masks(tp_set, tmp_path)
    assert fstats["tracks_kept"] == 1
    assert fstats["tracks_dropped"] == 1
    assert filtered.tracks[0].track_id == 1


def test_polygon_border_and_folder_import_masks(tmp_path: Path):
    poly_m = masksmod.mask_from_polygons(100, 80, [[(10, 10), (40, 10), (40, 40), (10, 40)]], mode="exclude")
    assert bool(poly_m[25, 25]) is False
    assert bool(poly_m[5, 5]) is True

    inc_m = masksmod.mask_from_polygons(100, 80, [[(10, 10), (40, 10), (40, 40), (10, 40)]], mode="include")
    assert bool(inc_m[25, 25]) is True
    assert bool(inc_m[5, 5]) is False

    border_m = masksmod.mask_from_border_margin(100, 80, 10)
    assert bool(border_m[0, 0]) is False
    assert bool(border_m[40, 50]) is True

    ext_dir = tmp_path / "ext_masks"
    ext_dir.mkdir()
    Image.fromarray((inc_m.astype(np.uint8) * 255), "L").save(ext_dir / "IMG_1_mask.png")
    n = masksmod.import_masks_folder(tmp_path, ext_dir, ["IMG_1.jpg", "IMG_2.jpg"])
    assert n == 1
    assert masksmod.MaskStore(tmp_path).has_mask("IMG_1.jpg")
    assert not masksmod.MaskStore(tmp_path).has_mask("IMG_2.jpg")


def test_phase8a_dialogs_headless(tmp_path: Path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from mmvii_studio.gui.phase8_dialogs import GenerateMasksDialog, ImportCameraRefDialog

    _ = QApplication.instance() or QApplication([])

    csv_p = tmp_path / "cams.csv"
    csv_p.write_text("label,lon,lat,alt,yaw\nA.jpg,-123.0,49.25,100.0,15.0\n", encoding="utf-8")

    d1 = ImportCameraRefDialog(tmp_path, default_crs="EPSG:4326")
    d1.csv_edit.setText(str(csv_p))
    d1._update_preview(csv_p)
    assert "Detected 1 camera" in d1.preview_lbl.text()
    d1.dz_spin.setValue(0.30)
    assert d1.gnss_offset().dz_m == pytest.approx(0.30)
    d1.close()

    d2 = GenerateMasksDialog(tmp_path)
    d2.tol_spin.setValue(35.0)
    d2.largest_cb.setChecked(True)
    cfg = d2.config()
    assert cfg.tolerance == pytest.approx(35.0)
    assert cfg.keep_largest_component is True
    d2.close()
