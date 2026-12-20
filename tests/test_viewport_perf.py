import os
import time
from threading import Event

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from mmvii_studio import geodata
from mmvii_studio.gui import photo_view
from mmvii_studio.gui.scene_view import SceneView


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait_for(app, predicate):
    end = time.monotonic() + 6
    while not predicate() and time.monotonic() < end:
        app.processEvents()
        time.sleep(.005)
    assert predicate()


def test_cached_navigation_and_stale_decode(app, tmp_path, monkeypatch):
    files = [tmp_path / f"{i}.png" for i in range(6)]
    for i, path in enumerate(files):
        Image.new("RGB", (50 + i, 20), "blue").save(path)
    calls = []
    release = Event()
    decode = photo_view._decode_image

    def slow(path, stretch):
        calls.append(path)
        if path == files[0]:
            release.wait(3)
        return decode(path, stretch)

    monkeypatch.setattr(photo_view, "_decode_image", slow)
    view = photo_view.PhotoView()
    view.set_photo("0", files[0], [], neighbors=[files[1]])
    wait_for(app, lambda: len(view._cache) == 1)
    view.set_photo("1", files[1], [], neighbors=[files[2], files[0]])
    assert view.canvas._img_w == 51
    release.set()
    wait_for(app, lambda: not view._running)
    assert calls.count(files[1]) == 1 and view.canvas._img_w == 51
    for path in files[2:]:
        view.set_photo(path.name, path, [])
        wait_for(app, lambda: not view._running)
    assert len(view._cache) == 4
    Image.new("RGB", (120, 75)).save(files[-1])
    view.set_photo(files[-1].name, files[-1], [])
    wait_for(app, lambda: view.canvas._img_w == 120)
    view.cb_stretch.toggle()
    wait_for(app, lambda: not view._running)
    assert calls.count(files[-1]) == 3
    view.reset_photos()
    assert not view._cache and view.canvas._pixmap_item is None


def test_vtk_color_buffer_and_budget(app):
    pv = pytest.importorskip("pyvista")
    view = SceneView()
    view.budget.setItemData(0, 5)
    view.plotter = pv.Plotter(off_screen=True)
    xyz = np.arange(36.).reshape(12, 3)
    pc = geodata.PointCloud(xyz, {"classification": np.arange(12)}, 12)
    try:
        view.set_data([], [], cloud_obj=pc)
        position = view.plotter.camera_position
        region = view._actors["Region box"][0]
        actor = view._actors["Dense cloud"][0]
        before = view._cloud_poly["RGB"].copy()
        view.cloud_mode.setCurrentText("Elevation")
        assert view._actors["Dense cloud"][0] is actor
        assert not np.array_equal(before, actor.mapper.dataset["RGB"])
        view.boxes["Dense cloud"].setChecked(False)
        view.budget.setCurrentIndex(0)
        assert view._cloud_poly.n_points == 5
        assert not view._actors["Dense cloud"][0].GetVisibility()
        assert view._actors["Region box"][0] is region
        assert view.plotter.camera_position == position
        view.budget.setCurrentIndex(2)
        assert view._cloud_poly.n_points == 12
        np.testing.assert_array_equal(pc.xyz, np.arange(36.).reshape(12, 3))
    finally:
        view.plotter.close()
