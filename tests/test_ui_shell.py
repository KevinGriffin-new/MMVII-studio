"""Headless Qt tests for the Metashape Pro 2.3.2 UI shell (menus, docks, Reference modes, Photos, Jobs)."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication

from mmvii_studio import lens as lensmod
from mmvii_studio import mmvii_ori
from mmvii_studio.gui import main_window as gui
from mmvii_studio.project import Project


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _make_window(tmp_path, monkeypatch):
    store = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(gui, "QSettings", lambda *a: store)
    return gui.MainWindow()


def test_metashape_menu_bar_and_five_docks(app, tmp_path, monkeypatch):
    win = _make_window(tmp_path, monkeypatch)
    try:
        titles = [a.text().replace("&", "") for a in win.menuBar().actions()]
        assert titles == ["File", "Edit", "View", "Workflow", "Model", "Photo", "Ortho", "Tools", "Help"]
        dock_titles = {win.workspace_dock.windowTitle(), win.reference_dock.windowTitle(),
                       win.photos_dock.windowTitle(), win.log_dock.windowTitle(),
                       win.jobs_dock.windowTitle()}
        assert dock_titles == {"Workspace", "Reference", "Photos", "Console", "Jobs"}
        assert win.main_toolbar is not None
    finally:
        win.close()
        app.processEvents()


def test_reference_pane_view_modes_and_control_check_toggle(app, tmp_path, monkeypatch):
    Image.new("RGB", (200, 100), (120, 130, 140)).save(tmp_path / "cam1.png")
    rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    ori = mmvii_ori.MMVIIOrientation(
        name="Ori1",
        folder=tmp_path / "MMVII-PhgrProj" / "Ori" / "Ori1",
        poses=[mmvii_ori.MMVIICameraPose("cam1.png", "Cal1", (500_000.0, 5_400_000.0, 100.0), rot)],
        calibrations={"Cal1": lensmod.Calibration("MMVII", 200, 100, f=200.0)},
    )
    mmvii_ori.write_orientation(ori.folder, ori)
    # Write a minimal MMVII GCP set directly
    gcp_dir = tmp_path / "MMVII-PhgrProj" / "ObjCoordWorld" / "Ctrl"
    gcp_dir.mkdir(parents=True)
    (gcp_dir / "MesGCP-Ctrl.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<Root><Data><SetGCP>
  <Name>"Ctrl"</Name>
  <SysCo>"EPSG:32610"</SysCo>
  <Measures>
    <el><Name>"GCP1"</Name><Pt>500000 5400000 0</Pt><Sigma2>0.02 0 0 0.02 0 0.04</Sigma2></el>
    <el><Name>"GCP2"</Name><Pt>500010 5400000 0</Pt><Sigma2>0.02 0 0 0.02 0 0.04</Sigma2></el>
  </Measures>
</SetGCP></Data></Root>""",
        encoding="utf-8",
    )

    proj = Project.open(tmp_path)
    proj.crs = "EPSG:32610"
    proj.scan_images()
    proj.save()

    win = _make_window(tmp_path, monkeypatch)
    try:
        win.open_project(tmp_path)
        assert win.reference_pane.images_table.rowCount() == 1
        assert win.reference_pane.gcp_table.rowCount() == 2
        assert "Control: 2  |  Check: 0" in win.reference_pane.summary_label.text()

        # Switch view modes on Reference pane
        win.reference_pane.set_view_mode("estimated")
        headers = [win.images_table.horizontalHeaderItem(c).text() for c in range(win.images_table.columnCount())]
        assert "Est X" in headers and "Source" in headers
        assert win.images_table.item(0, 2).text() == "MMVII"

        win.reference_pane.set_view_mode("errors")
        headers = [win.images_table.horizontalHeaderItem(c).text() for c in range(win.images_table.columnCount())]
        assert "Aligned" in headers and "Δ GPS (m)" in headers

        # Toggle GCP1 from Control -> Check via checkbox
        chk = win.gcp_table.item(0, 0)
        chk.setCheckState(Qt.CheckState.Unchecked)
        assert not win.reference_pane.marker_is_control("GCP1")
        assert "Control: 1  |  Check: 1" in win.reference_pane.summary_label.text()

        # Filter Photos by Marker GCP1 (projected inside cam1.png)
        win._filter_photos_by_marker("GCP1")
        assert win.photos_pane.list.count() == 1
        assert "Marker GCP1" in win.photos_pane.filter_label.text()
        win.photos_pane.clear_filter()
        assert "All photos (1)" in win.photos_pane.filter_label.text()

        # Workspace tree has project root & Add Chunk works
        assert win.workspace_pane.tree.topLevelItemCount() == 1
        win._add_chunk()
        assert win.workspace_pane.tree.topLevelItem(0).childCount() == 2
    finally:
        win.close()
        app.processEvents()


def test_jobs_pane_lifecycle(app, tmp_path, monkeypatch):
    win = _make_window(tmp_path, monkeypatch)
    try:
        jid = win.jobs_pane.start_job("ImportGCP", "MMVII")
        assert win.jobs_pane.table.rowCount() == 1
        assert win.jobs_pane.table.item(0, 3).text() == "Running"
        assert win.jobs_pane.act_cancel.isEnabled()
        win.jobs_pane.finish_job(jid, "Succeeded", "ok")
        assert win.jobs_pane.table.item(0, 3).text() == "Succeeded"
        assert not win.jobs_pane.act_cancel.isEnabled()
        win.jobs_pane.clear_history()
        assert win.jobs_pane.table.rowCount() == 0
    finally:
        win.close()
        app.processEvents()


def test_raw_and_braw_import_actions(app, tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import synth

    # Stage one Canon-like CR2 (TIFF container) and one synthetic .braw clip
    synth.make_canon_like_tiff(tmp_path, name="IMG_1001.CR2")
    braw_path = synth.make_braw(tmp_path / "CLIP_0001.braw", frames=12)

    win = _make_window(tmp_path, monkeypatch)
    try:
        assert not win.act_raw.isEnabled()
        assert not win.act_braw.isEnabled()

        win.open_project(tmp_path)
        assert win.act_raw.isEnabled()
        assert win.act_braw.isEnabled()

        win.import_braw_motion()
        assert (tmp_path / "CLIP_0001_attitude.csv").is_file()
        assert (tmp_path / "CLIP_0001.ori").is_file()
        assert "Camera motion read for 1 of 1 clip(s)" in win.log.toPlainText()
        assert braw_path.is_file()
    finally:
        win.close()
        app.processEvents()
