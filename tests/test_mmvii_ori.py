"""Tests for MMVII orientation/calibration XML I/O, lens conversion, MMVII ortho, and GUI wiring."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pyproj import CRS

from mmvii_studio import lens as lensmod
from mmvii_studio import mmvii_ori
from mmvii_studio import ortho as orthomod

SAMPLE_CALIB_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<Root>
   <Type>"MMVII_Serialization"</Type>
   <Version>"0.0.0"</Version>
   <Data>
      <InternalCalibration>
         <Name>"Calib-PerspCentral-Foc-28000_Cam-PENTAX_K5"</Name>
         <PixelFrame>
            <NbPix>1728 1152</NbPix>
         </PixelFrame>
         <Projection>"Stenope"</Projection>
         <Auxiliary>
            <SzBuffer>-1</SzBuffer>
            <Degree>3 1 1</Degree>
            <DegreeApproxInv>3 1 1</DegreeApproxInv>
            <IsFraserMode>1</IsFraserMode>
         </Auxiliary>
         <PerfectProj>
            <F>2112.217952097260422</F>
            <PP>856.867008742109419 577.613650928660491</PP>
         </PerfectProj>
         <Distorsion>
            <Radial>
               <K1>-0.09976637812756</K1>
               <K2>0.110628064042645</K2>
               <K3>0.019690051934468</K3>
            </Radial>
            <Decentric>
               <p1>-0.000000003177755</p1>
               <p2>0.000000086257484</p2>
            </Decentric>
            <Polynomial>
               <b1>-0.000001342233657</b1>
               <b2>0.000000013881794</b2>
            </Polynomial>
         </Distorsion>
      </InternalCalibration>
   </Data>
</Root>
"""

SAMPLE_ORI_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<Root>
   <Type>"MMVII_Serialization"</Type>
   <Version>"0.0.0"</Version>
   <Data>
      <CameraPose>
         <NameImage>"IMGP4168.JPG"</NameImage>
         <NameInternalCalib>"Calib-PerspCentral-Foc-28000_Cam-PENTAX_K5"</NameInternalCalib>
         <Center>5.203315710339428 0.801558951120939 2.104233883945823</Center>
         <RotMatrix>
            <AxeI>-0.16360794707346 0.050533795937991 0.985230315775202</AxeI>
            <AxeJ>0.115991824112041 0.992745533269003 -0.03165758856268</AxeJ>
            <AxeK>-0.979682773347357 0.109099228423211 -0.168282565834643</AxeK>
         </RotMatrix>
         <WPK>-147.044265252458558 -78.430678169693721 -144.664806564715178</WPK>
         <YPR>162.835583563307466 -80.140401697848631 -169.345942117534065</YPR>
      </CameraPose>
   </Data>
</Root>
"""


def test_read_mmvii_calibration_and_roundtrip(tmp_path):
    p = tmp_path / "Calib-PerspCentral-Test.xml"
    p.write_text(SAMPLE_CALIB_XML, encoding="utf-8")
    name, cal = mmvii_ori.read_mmvii_calibration(p)
    assert name == "Calib-PerspCentral-Foc-28000_Cam-PENTAX_K5"
    assert (cal.width, cal.height) == (1728, 1152)
    assert cal.f == pytest.approx(2112.2179520972604)
    assert cal.cx == pytest.approx(856.8670087421094 - 864.0)
    assert cal.cy == pytest.approx(577.6136509286605 - 576.0)
    assert cal.k1 == pytest.approx(-0.09976637812756)
    assert cal.k2 == pytest.approx(0.110628064042645)
    assert cal.k3 == pytest.approx(0.019690051934468)
    assert cal.p1 == pytest.approx(-3.177755e-9)
    assert cal.p2 == pytest.approx(8.6257484e-8)
    assert cal.b1 == pytest.approx(-1.342233657e-6 * cal.f)
    assert cal.b2 == pytest.approx(1.3881794e-8 * cal.f)

    # Round-trip MMVII -> Metashape XML -> MMVII XML
    ms_xml = lensmod.write_metashape_calibration(tmp_path / "ms_calib.xml", cal)
    cal_ms = lensmod.read_metashape_calibration(ms_xml)
    out_xml = mmvii_ori.write_mmvii_calibration(tmp_path / "Calib-Roundtrip.xml", name, cal_ms)
    name2, cal2 = mmvii_ori.read_mmvii_calibration(out_xml)
    assert name2 == name
    for attr in lensmod.PARAMS:
        assert getattr(cal2, attr) == pytest.approx(getattr(cal, attr), rel=1e-9, abs=1e-12)


def test_read_write_mmvii_pose_and_orientation(tmp_path):
    ori_dir = tmp_path / "MMVII-PhgrProj" / "Ori" / "Ref"
    ori_dir.mkdir(parents=True)
    (ori_dir / "Calib-PerspCentral-Foc-28000_Cam-PENTAX_K5.xml").write_text(SAMPLE_CALIB_XML, encoding="utf-8")
    (ori_dir / "Ori-PerspCentral-IMGP4168.JPG.xml").write_text(SAMPLE_ORI_XML, encoding="utf-8")

    assert mmvii_ori.list_orientations(tmp_path) == [ori_dir]
    ori = mmvii_ori.read_orientation(ori_dir)
    assert ori.name == "Ref"
    assert len(ori.poses) == 1
    pose = ori.poses[0]
    assert pose.image == "IMGP4168.JPG"
    assert pose.center == pytest.approx((5.203315710339428, 0.801558951120939, 2.104233883945823))
    # RotMatrix is orthonormal: R^T R = I, det = +1
    np.testing.assert_allclose(pose.rot.T @ pose.rot, np.eye(3), atol=1e-6)
    assert np.linalg.det(pose.rot) == pytest.approx(1.0, abs=1e-6)
    assert ori.calibration_for(pose) is not None

    out_dir = tmp_path / "MMVII-PhgrProj" / "Ori" / "Copy"
    mmvii_ori.write_orientation(out_dir, ori)
    ori2 = mmvii_ori.read_orientation(out_dir)
    assert len(ori2.poses) == 1
    assert ori2.poses[0].center == pytest.approx(pose.center)
    np.testing.assert_allclose(ori2.poses[0].rot, pose.rot, atol=1e-12)
    assert mmvii_ori.rotation_angle_deg(pose.rot, ori2.poses[0].rot) < 1e-6


def test_project_world_points_nadir_camera():
    # Nadir camera looking straight down: x = East, y = South (-North), z = Down (-Up)
    rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    pose = mmvii_ori.MMVIICameraPose("img.tif", "cal", (500_000.0, 5_400_000.0, 100.0), rot)
    cal = lensmod.Calibration("MMVII", 200, 100, f=200.0)
    # Point directly below camera maps to image centre (100, 50)
    u, v = mmvii_ori.project_world_points(pose, cal, np.array([500_000.0, 5_400_000.0, 0.0]))
    assert u == pytest.approx(100.0)
    assert v == pytest.approx(50.0)
    # 10 m east and 5 m north at 100 m depth -> du = +20 px, dv = -10 px
    u2, v2 = mmvii_ori.project_world_points(pose, cal, np.array([500_010.0, 5_400_005.0, 0.0]))
    assert u2 == pytest.approx(120.0)
    assert v2 == pytest.approx(40.0)
    # Point above (behind) camera returns NaN
    u3, v3 = mmvii_ori.project_world_points(pose, cal, np.array([500_000.0, 5_400_000.0, 150.0]))
    assert np.isnan(u3) and np.isnan(v3)


def test_orthorectify_mmvii_level_plane(tmp_path):
    # Create two synthetic nadir images with distinct colours at East=500000 and East=500030
    w, h, f = 120, 100, 200.0
    for name, color in (("cam1.png", (200, 40, 40)), ("cam2.png", (40, 40, 200))):
        img = np.full((h, w, 3), color, dtype=np.uint8)
        Image.fromarray(img).save(tmp_path / name)

    rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    cal = lensmod.Calibration("MMVII", w, h, f=f)
    ori = mmvii_ori.MMVIIOrientation(
        name="TestOri",
        folder=tmp_path / "MMVII-PhgrProj" / "Ori" / "TestOri",
        poses=[
            mmvii_ori.MMVIICameraPose("cam1.png", "Calib1", (500_000.0, 5_400_000.0, 100.0), rot),
            mmvii_ori.MMVIICameraPose("cam2.png", "Calib1", (500_030.0, 5_400_000.0, 100.0), rot),
        ],
        calibrations={"Calib1": cal},
    )
    mmvii_ori.write_orientation(ori.folder, ori)
    res = orthomod.orthorectify_mmvii(
        ori.folder, tmp_path, CRS.from_epsg(32610),
        orthomod.OrthoSettings(dem=None, dem_label="plane", height=0.0, resolution=1.0),
    )
    assert res is not None
    prod = res.products[0]
    assert prod.kind == "ortho"
    assert prod.info["images_used"] == 2
    assert prod.path(res.out_dir, "tif").is_file()
    assert prod.path(res.out_dir, "source").is_file()


def test_main_window_auto_loads_mmvii_orientation(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from mmvii_studio.gui import main_window as gui
    from mmvii_studio.project import Project

    app = QApplication.instance() or QApplication([])
    store = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(gui, "QSettings", lambda *a: store)

    # Create one image and matching MMVII orientation
    Image.new("RGB", (1728, 1152), (100, 120, 140)).save(tmp_path / "IMGP4168.JPG")
    ori_dir = tmp_path / "MMVII-PhgrProj" / "Ori" / "Ref"
    ori_dir.mkdir(parents=True)
    (ori_dir / "Calib-PerspCentral-Foc-28000_Cam-PENTAX_K5.xml").write_text(SAMPLE_CALIB_XML, encoding="utf-8")
    (ori_dir / "Ori-PerspCentral-IMGP4168.JPG.xml").write_text(SAMPLE_ORI_XML, encoding="utf-8")

    proj = Project.open(tmp_path)
    proj.scan_images()
    proj.save()

    win = gui.MainWindow()
    try:
        win.open_project(tmp_path)
        assert win.mmvii_ori is not None
        assert win.mmvii_ori.name == "Ref"
        assert win.act_ortho.isEnabled()
        assert win.act_native_export_calib.isEnabled()
        assert win.scene_view.boxes["MMVII cameras"].isEnabled()
        headers = [win.lens_view.params.horizontalHeaderItem(c).text()
                   for c in range(win.lens_view.params.columnCount())]
        assert any(h.startswith("MMVII (Ref)") for h in headers)
    finally:
        win.close()
        app.processEvents()


def test_native_calibintr_orientation(tmp_path):
    old = "Calib-PerspCentral-Foc-28000_Cam-PENTAX_K5"
    name = "CalibIntr_CamPENTAX_K5_Foc28000"
    (tmp_path / f"{name}.xml").write_text(SAMPLE_CALIB_XML.replace(old, name))
    (tmp_path / "Ori-PerspCentral-IMGP4168.JPG.xml").write_text(SAMPLE_ORI_XML.replace(old, name))
    ori = mmvii_ori.read_orientation(tmp_path)
    assert ori.calibration_for(ori.poses[0]) is ori.calibrations[name]
    mmvii_ori.write_orientation(tmp_path / "copy", ori)
    assert (tmp_path / "copy" / f"{name}.xml").is_file()
