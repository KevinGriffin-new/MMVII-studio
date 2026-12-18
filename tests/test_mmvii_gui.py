"""Headless Qt smoke tests: no renderer, photos, native MMVII or network."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import sys
import time

import pytest
from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from mmvii_studio import gcp, mmvii
from mmvii_studio.gui.mmvii_dialog import ExecutableDialog, MMVIIWorker

FAKE = Path(__file__).with_name("fake_mmvii.py")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    store = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(mmvii, "_settings", lambda: store)
    monkeypatch.delenv("MMVII_BIN", raising=False)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: None)
    return store


def test_executable_dialog_persists_and_resets(app, settings):
    dialog = ExecutableDialog(settings)
    dialog.path.setText(sys.executable)
    dialog.accept()
    assert mmvii.configured_executable() == str(Path(sys.executable).resolve())
    dialog = ExecutableDialog(settings)
    assert dialog.path.text() == str(Path(sys.executable).resolve())
    dialog.path.clear()
    dialog.accept()
    assert mmvii.configured_executable() == ""


def test_worker_keeps_event_loop_responsive_and_cancels(app, tmp_path):
    worker = MMVIIWorker(mmvii.run_job, args=[str(FAKE), "sleep"], cwd=tmp_path, exe=sys.executable)
    outcomes, beats = [], []
    worker.cancelled.connect(lambda: outcomes.append("cancelled"))
    worker.succeeded.connect(lambda _: outcomes.append("succeeded"))
    worker.failed.connect(lambda e: outcomes.append(e))
    loop = QEventLoop()
    worker.finished.connect(loop.quit)
    beat = QTimer()
    beat.timeout.connect(lambda: beats.append(True))
    beat.start(10)
    QTimer.singleShot(100, worker.cancel)
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(worker.cancel)
    guard.start(5000)
    try:
        worker.start()
        loop.exec()
    finally:
        worker.cancel()
        assert worker.wait(6000)
        beat.stop()
        guard.stop()
    assert outcomes == ["cancelled"] and len(beats) >= 2


def _until(app, predicate, seconds=5):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert predicate()


def test_main_window_runs_gcp_off_thread_and_restores_actions(app, tmp_path, settings, monkeypatch):
    if os.name == "nt":
        pytest.skip("GCP fake executable uses Python shebang; worker test uses python.exe")
    from mmvii_studio.gui import main_window as gui
    from mmvii_studio.project import Project
    fake = tmp_path / "fake MMVII"
    fake.write_text(f"#!{sys.executable}\n" + FAKE.read_text())
    fake.chmod(0o755)
    mmvii.set_executable(str(fake))
    # Redirect only MainWindow's store to keep this test out of real preferences.
    monkeypatch.setattr(gui, "QSettings", lambda *a: settings)
    window = gui.MainWindow()
    window.project = Project.open(tmp_path)
    window._update_actions()
    try:
        window._start_mmvii("GCP import", gcp.import_with_mmvii, root=tmp_path,
                            set_name="Ctrl", points=[gcp.GCP("A", 1, 2, 3)], crs="")
        assert not window.act_open.isEnabled() and not window.act_gcp.isEnabled()
        assert window.act_native_cancel.isEnabled() and not window.act_ms_cancel.isEnabled()
        _until(app, lambda: window.native_worker is None)
        assert window.act_open.isEnabled() and window.act_gcp.isEnabled()
        assert not window.act_native_cancel.isEnabled()
        assert "GCP import succeeded" in window.log.toPlainText()
        assert gcp.list_mmvii_sets(tmp_path)[0].points[0].name == "A"
        window.diagnose_mmvii()
        _until(app, lambda: window.native_worker is None)
        assert "raw-photo alignment: unsupported" in window.log.toPlainText()
    finally:
        if window.native_worker is not None:
            window.cancel_mmvii()
            _until(app, lambda: window.native_worker is None)
        window.close()


def test_close_cancels_without_destroying_running_thread(app, tmp_path, settings, monkeypatch):
    from mmvii_studio.gui import main_window as gui
    monkeypatch.setattr(gui, "QSettings", lambda *a: settings)
    window = gui.MainWindow()
    try:
        window._start_mmvii("test", mmvii.run_job, args=[str(FAKE), "sleep"],
                            cwd=tmp_path, exe=sys.executable)
        assert not window.close()  # first close requests cancellation, not destruction
        _until(app, lambda: window.native_worker is None)
        assert "cancelled" in window.log.toPlainText()
        assert window.close()
    finally:
        if window.native_worker is not None:
            window.cancel_mmvii()
            _until(app, lambda: window.native_worker is None)
        window.close()
