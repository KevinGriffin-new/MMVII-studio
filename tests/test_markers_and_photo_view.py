"""Tests for 2D marker persistence, MMVII MesIm XML / ImportMesImGCP export, and PhotoView pinning."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import sys

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from mmvii_studio import lens as lensmod
from mmvii_studio import markers
from mmvii_studio import mmvii_ori
from mmvii_studio.gui import main_window as gui
from mmvii_studio.project import Project


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_marker_store_json_and_mesim_xml_roundtrip(tmp_path):
    store = markers.MarkerStore()
    store.set_obs(markers.MarkerObs("GCP1", "sub/IMGP4168.JPG", 430.526, 227.090, state="pinned", sigma=0.5))
    store.set_obs(markers.MarkerObs("GCP2", "sub/IMGP4168.JPG", 495.718, 454.826, state="detected", sigma=1.0))
    store.set_obs(markers.MarkerObs("GCP1", "sub/IMGP4169.JPG", 120.25, 310.75, state="pinned"))
    store.set_obs(markers.MarkerObs("GCP3", "sub/IMGP4168.JPG", 10.0, 20.0, state="blocked"))

    assert store.count_for_image("sub/IMGP4168.JPG") == 2
    assert store.count_for_marker("GCP1") == 2

    store.save(tmp_path)
    loaded = markers.MarkerStore.load(tmp_path)
    assert loaded.count_for_image("IMGP4168.JPG") == 2
    assert loaded.get("IMGP4168.JPG", "GCP1").u == pytest.approx(430.526)

    # Write native MMVII MesIm-*.xml and read back
    mesim_dir = tmp_path / "MMVII-PhgrProj" / "PointsMeasure" / "StudioMarkers"
    written = markers.write_mesim_xml(mesim_dir, loaded)
    assert [p.name for p in written] == ["MesIm-IMGP4168.JPG.xml", "MesIm-IMGP4169.JPG.xml"]
    parsed = markers.read_mesim_dir(mesim_dir)
    assert len(parsed) == 3  # blocked obs excluded
    by_pair = {(o.image_key, o.marker): o for o in parsed}
    assert by_pair[("IMGP4168.JPG", "GCP1")].u == pytest.approx(430.526)
    assert by_pair[("IMGP4168.JPG", "GCP1")].sigma == pytest.approx(0.5)


def test_export_with_mmvii_import_mesim_gcp_fake_binary(tmp_path):
    if os.name == "nt":
        pytest.skip("Fake executable uses POSIX Python shebang")
    fake = tmp_path / "fake_mmvii"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        "from mmvii_studio import markers\n"
        "assert sys.argv[1] == 'ImportMesImGCP'\n"
        "src, fmt, out_set = Path(sys.argv[2]), sys.argv[3], sys.argv[4]\n"
        "assert fmt == 'NIXY'\n"
        "store = markers.MarkerStore()\n"
        "for ln in src.read_text().splitlines():\n"
        "    m, im, u, v = ln.split()\n"
        "    store.set_obs(markers.MarkerObs(m, im, float(u), float(v)))\n"
        "markers.write_mesim_xml(Path('MMVII-PhgrProj') / 'PointsMeasure' / out_set, store)\n"
        "print('ImportMesImGCP ok')\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    store = markers.MarkerStore([markers.MarkerObs("GCP 1", "cam1.png", 100.5, 50.25)])
    out = markers.export_with_mmvii(tmp_path, "Pins", store, exe=str(fake))
    assert "ImportMesImGCP ok" in out
    parsed = markers.read_mesim_dir(tmp_path / "MMVII-PhgrProj" / "PointsMeasure" / "Pins")
    assert len(parsed) == 1
    assert parsed[0].marker == "GCP_1"
    assert parsed[0].u == pytest.approx(100.5)


def test_photo_viewer_projected_flags_pinning_and_stepping(app, tmp_path, monkeypatch):
    store = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(gui, "QSettings", lambda *a: store)

    # Two synthetic images + nadir MMVII orientation + 1 GCP projected into cam1
    Image.new("RGB", (200, 100), (140, 150, 160)).save(tmp_path / "cam1.png")
    Image.new("RGB", (200, 100), (160, 150, 140)).save(tmp_path / "cam2.png")
    rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    ori = mmvii_ori.MMVIIOrientation(
        name="Ori1",
        folder=tmp_path / "MMVII-PhgrProj" / "Ori" / "Ori1",
        poses=[
            mmvii_ori.MMVIICameraPose("cam1.png", "Cal1", (500_000.0, 5_400_000.0, 100.0), rot),
            mmvii_ori.MMVIICameraPose("cam2.png", "Cal1", (500_050.0, 5_400_000.0, 100.0), rot),
        ],
        calibrations={"Cal1": lensmod.Calibration("MMVII", 200, 100, f=200.0)},
    )
    mmvii_ori.write_orientation(ori.folder, ori)
    gcp_dir = tmp_path / "MMVII-PhgrProj" / "ObjCoordWorld" / "Ctrl"
    gcp_dir.mkdir(parents=True)
    (gcp_dir / "MesGCP-Ctrl.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<Root><Data><SetGCP>
  <Name>"Ctrl"</Name>
  <SysCo>"EPSG:32610"</SysCo>
  <Measures>
    <el><Name>"GCP1"</Name><Pt>500000 5400000 0</Pt><Sigma2>0.02 0 0 0.02 0 0.04</Sigma2></el>
  </Measures>
</SetGCP></Data></Root>""",
        encoding="utf-8",
    )

    proj = Project.open(tmp_path)
    proj.crs = "EPSG:32610"
    proj.scan_images()
    proj.save()

    win = gui.MainWindow()
    try:
        win.open_project(tmp_path)
        win.open_photo("cam1.png")
        assert win.tabs.currentWidget() is win.photo_view
        assert win.photo_view.active_marker() == "GCP1"
        # Gray projected estimate at (100, 50)
        assert len(win.photo_view._overlays) == 1
        ov = win.photo_view._overlays[0]
        assert ov.pinned is None
        assert ov.projected == pytest.approx((100.0, 50.0))

        # Pin GCP1 at (101.25, 49.5)
        win._on_marker_pinned("cam1.png", "GCP1", 101.25, 49.5)
        assert win.marker_store.count_for_marker("GCP1") == 1
        assert win.reference_pane.gcp_table.item(0, 7).text() == "1"  # Proj column updated
        assert win.act_write_mesim.isEnabled()
        assert win.photo_view._overlays[0].pinned == pytest.approx((101.25, 49.5))

        # Write native MesIm XML directly
        win.write_mesim_xml(set_name="TestPins")
        xml_path = tmp_path / "MMVII-PhgrProj" / "PointsMeasure" / "TestPins" / "MesIm-cam1.png.xml"
        assert xml_path.is_file()

        # PgDown steps to cam2 inside PhotoView
        win._step_photo_next()
        assert win.photo_view.image_path == "cam2.png"

        # Remove pin and verify persistence updates
        win._on_marker_removed("cam1.png", "GCP1")
        assert win.marker_store.count_for_marker("GCP1") == 0
    finally:
        win.close()
        app.processEvents()
