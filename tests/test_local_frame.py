import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from mmvii_studio import geodata, wizard
from mmvii_studio.gui.frame_dialog import FrameDialog
from mmvii_studio.gui.scene_view import SceneCamera, SceneView
from mmvii_studio.local_frame import LocalFrame


ORIGIN = np.array([500000.125, 5500000.012, 73.5])
POINTS = ORIGIN + [[0, 0, 0], [0, 2, 0], [-3, 1, 0]]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_frame_axes_scale_and_precision(tmp_path):
    f = LocalFrame(POINTS, 1.0)
    assert f.units == "m" and f.scale == .5
    assert np.linalg.det(f.axes) == pytest.approx(1)
    np.testing.assert_allclose(f.local(POINTS), [[0, 0, 0], [1, 0, 0], [.5, 1.5, 0]])
    p = ORIGIN + [.001, -.002, .003]
    np.testing.assert_allclose(f.source(f.local(p)), p, rtol=0, atol=1e-9)
    f.save(tmp_path)
    saved = LocalFrame.load(tmp_path)
    np.testing.assert_array_equal(saved.points, POINTS)
    assert saved.distance_m == 1.
    assert "unverified" in LocalFrame(POINTS).units


@pytest.mark.parametrize("points,length", [
    (np.zeros((3, 3)), None), (np.arange(9).reshape(3, 3), 1),
    (POINTS, 0), (POINTS, -1), (POINTS, np.inf), (POINTS * np.nan, None),
])
def test_reject_invalid(points, length):
    with pytest.raises(ValueError):
        LocalFrame(points, length)


def test_local_export_retains_vertices_and_rotates_normals(tmp_path):
    src, dest = tmp_path / "orig.ply", tmp_path / "local.ply"
    props = {"classification": np.arange(3, dtype=np.uint8),
             "nx": np.zeros(3), "ny": np.ones(3), "nz": np.zeros(3)}
    geodata.write_ply(src, POINTS, props)
    original = src.read_bytes()
    f = LocalFrame(POINTS, 1.)
    with pytest.raises(ValueError):
        f.export_cloud(src, src)
    f.export_cloud(src, dest)
    out = geodata.read_ply(dest)
    np.testing.assert_array_equal(out.xyz, f.local(POINTS))
    np.testing.assert_array_equal(out.props["classification"], props["classification"])
    np.testing.assert_array_equal(out.props["nx"], np.ones(3))
    np.testing.assert_array_equal(out.props["ny"], np.zeros(3))
    assert src.read_bytes() == original


@pytest.mark.parametrize("workflow", ["local_object", "turntable_masks", "close_range_metrology"])
def test_wizard_offers_frame(workflow, tmp_path):
    info = wizard.build_recommendation_for_workflow(workflow, wizard.FolderScanSummary(str(tmp_path)))
    assert any("Define local frame" in step.menu_or_tool for step in info.steps)


def test_frame_editor_controls_and_save(app, tmp_path):
    view = SceneView()
    view.set_data([], [(str(i), *p) for i, p in enumerate(POINTS)])
    dlg = FrameDialog(view, tmp_path)
    assert not dlg.save_button.isEnabled()
    for i in range(3):
        dlg.controls[i].activated.emit(i + 1)
    assert dlg.save_button.isEnabled()
    dlg.distance.setText("0")
    assert not dlg.save_button.isEnabled()
    dlg.distance.setText("1")
    dlg.save_button.click()
    assert LocalFrame.load(tmp_path).scale == .5


def test_frame_vtk_picking_rotation_and_budget(app, tmp_path):
    pv = pytest.importorskip("pyvista")
    view = SceneView()
    p = view.plotter = pv.Plotter(off_screen=True, window_size=(640, 480))
    try:
        view.frame = LocalFrame(POINTS, 1.)
        pc = geodata.PointCloud(POINTS.copy(), {}, 3)
        cam = SceneCamera("photo.jpg", tuple(POINTS[2]), np.eye(3))
        view.set_data([], [], aligned=[cam], cloud_obj=pc)
        np.testing.assert_allclose(view._cams["photo.jpg"].rot, view.frame.axes)
        np.testing.assert_allclose(view._cloud_poly.points, view.frame.local(POINTS))
        region = view.current_region()
        assert region.mask(POINTS).all()
        p.view_xy()
        p.reset_camera()
        renderer = p.renderer
        renderer.SetWorldPoint(0, 0, 0, 1)
        renderer.WorldToDisplay()
        x, y, _ = renderer.GetDisplayPoint()
        dlg = FrameDialog(view, tmp_path)
        dlg.start_pick(0)
        iren = p.iren.interactor
        iren.SetEventPosition(round(x), round(y))
        iren.InvokeEvent("RightButtonPressEvent")
        assert dlg._pick_id is None
        np.testing.assert_allclose([float(e.text()) for e in dlg.fields[0]], ORIGIN, rtol=0, atol=1e-8)
        dlg.reject()
        view.budget.setCurrentIndex(2)
        np.testing.assert_allclose(view._cloud_poly.points, view.frame.local(POINTS))
        assert view.current_region() is region
        view.frame = None
        view.set_data(*view._pending[0], **view._pending[1])
        np.testing.assert_allclose(view.source_xyz(view._cloud_poly.points), POINTS, rtol=0, atol=1e-8)
    finally:
        p.close()


def test_project_reload_and_toggle(app, tmp_path, monkeypatch):
    from mmvii_studio.gui.main_window import MainWindow
    from mmvii_studio.project import Project
    from mmvii_studio.exif import ImageInfo

    project = Project(root=tmp_path, crs="LOCAL", images=[ImageInfo(path="bench.png", width=40, height=60)])
    project.save()
    original = (tmp_path / "studio.json").read_bytes()
    window = MainWindow()
    monkeypatch.setattr(window.scene_view, "ensure_plotter", lambda: None)
    try:
        window.open_project(tmp_path)
        window.define_frame()
        dlg = window.frame_dialog
        for i, xyz in enumerate(POINTS):
            dlg.fill(i, xyz)
        dlg.distance.setText("1.0")
        dlg.save_button.click()
        assert window.scene_view.frame.scale == .5
        window.act_use_frame.setChecked(False)
        assert window.scene_view.frame is None
        window.open_project(tmp_path)
        assert window.scene_view.frame.scale == .5
        assert window.act_use_frame.isChecked()
        assert (tmp_path / "studio.json").read_bytes() == original
    finally:
        window.close()
